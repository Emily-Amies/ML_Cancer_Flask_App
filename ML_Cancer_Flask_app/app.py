from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from utils.logger_config import logger

app = Flask(__name__)

CONFIDENCE_RESULTS = []
BIOMARKER_RESULTS = []


@app.route("/")
def home():
    logger.info("Home page accessed")
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    try:
        logger.info("Upload route accessed")

        if "file" not in request.files:
            logger.warning("Upload failed: no file found in request")
            return "No file uploaded", 400

        uploaded_file = request.files["file"]

        if uploaded_file.filename == "":
            logger.warning("Upload failed: empty filename")
            return "No file selected", 400

        logger.info(f"File uploaded: {uploaded_file.filename}")

        df = pd.read_csv(uploaded_file)
        logger.info(f"Uploaded dataframe loaded with shape {df.shape}")

        logger.info("Loading model artefacts")
        top_genes = joblib.load("./models/top_genes.pkl")
        scaler = joblib.load("./models/scaler.pkl")
        pca = joblib.load("./models/pca.pkl")
        rf_model = joblib.load("./models/rf_model.pkl")
        gene_importance = joblib.load("./models/gene_importance.pkl")
        reference = pd.read_csv("./models/pca_training_coordinates.csv")
        logger.info("Model artefacts loaded successfully")

        missing_genes = set(top_genes) - set(df.columns)

        if missing_genes:
            logger.error(
                f"Uploaded file is missing {len(missing_genes)} required genes"
            )
            return (
                f"Uploaded file is missing required genes: {list(missing_genes)[:10]}",
                400,
            )

        df_hvg = df[top_genes]
        logger.info(f"Selected HVG dataframe with shape {df_hvg.shape}")

        X_scaled = scaler.transform(df_hvg)
        logger.info("Scaling complete")

        X_pca = pca.transform(X_scaled)
        logger.info(f"PCA transformation complete with shape {X_pca.shape}")

        predictions = rf_model.predict(X_pca)
        logger.info(f"Generated predictions for {len(predictions)} samples")

        probabilities = rf_model.predict_proba(X_pca)
        confidence_values = probabilities.max(axis=1) * 100
        logger.info("Prediction confidence calculated")

        # Confidence

        confidence_results = []

        for i, pred in enumerate(predictions):
            confidence_results.append(
                {
                    "sample": f"Sample {i + 1}",
                    "prediction": pred,
                    "confidence": round(confidence_values[i], 1),
                }
            )

        global CONFIDENCE_RESULTS
        CONFIDENCE_RESULTS = confidence_results
        logger.info("Confidence results stored")

        # PCA plot

        logger.info("Generating PCA plot")

        plt.figure(figsize=(8, 6))

        sns.scatterplot(data=reference, x="PC1", y="PC2", hue="Class", alpha=0.6)

        for i, pred in enumerate(predictions):
            plt.scatter(X_pca[i, 0], X_pca[i, 1], marker="X", s=250, color="black")

            plt.annotate(
                pred,
                (X_pca[i, 0], X_pca[i, 1]),
                xytext=(5, 5),
                textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8),
            )

        plt.title("PCA Projection")
        plt.tight_layout()
        plt.savefig("./static/pca_plot.png")
        plt.close()

        logger.info("PCA plot saved to ./static/pca_plot.png")

        logger.info("Calculating biomarker contributions")

        if isinstance(gene_importance, pd.DataFrame):
            gene_importance = gene_importance.set_index("Gene")["Importance"]
            logger.info("Gene importance dataframe converted to series")

        # Biomarkers

        biomarker_results = []

        for i in range(df_hvg.shape[0]):
            sample_expression = df_hvg.iloc[i]

            contributions = sample_expression * gene_importance

            top_contributors = contributions.sort_values(ascending=False).head(10)

            sample_biomarkers = []

            for gene, score in top_contributors.items():
                sample_biomarkers.append(
                    {
                        "gene": gene,
                        "contribution": round(score, 4),
                        "expression": round(sample_expression[gene], 4),
                    }
                )

            biomarker_results.append(
                {
                    "sample": f"Sample {i + 1}",
                    "prediction": predictions[i],
                    "biomarkers": sample_biomarkers,
                }
            )

        global BIOMARKER_RESULTS
        BIOMARKER_RESULTS = biomarker_results

        logger.info("Biomarker results stored")
        logger.info("Analysis completed successfully")

        return render_template("analysis_complete.html")

    except Exception as error:
        logger.exception(f"Analysis failed: {error}")
        return f"Analysis failed: {error}", 500


@app.route("/plot")
def plot():
    logger.info("PCA plot page accessed")
    return render_template("plot.html")


@app.route("/confidence")
def confidence():
    logger.info("Classifier results page accessed")

    return render_template("confidence.html", results=CONFIDENCE_RESULTS)


@app.route("/biomarkers")
def biomarkers():
    logger.info("Biomarkers page accessed")

    return render_template("biomarkers.html", results=BIOMARKER_RESULTS)


if __name__ == "__main__":
    logger.info("Starting Flask app")
    app.run(debug=True)
