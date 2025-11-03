# 🏡 California Housing Price Prediction

> 🚀 *An end-to-end Machine Learning project that predicts median house values in California using the famous Housing dataset.*

---

## 🌟 Overview

This project demonstrates a **complete machine learning pipeline** — from **data preprocessing** and **model training** to **saving** and **using** the trained model for **predictions**.

It predicts the **median house value** in California districts based on features such as income, location, population, and proximity to the ocean.

---

## ⚠️ Important Note

> 🧩 The files `model.pkl` and `pipeline.pkl` are **not included** in this repository due to their large size.
> When you **run `main.py` for the first time on your PC**, both files will be **automatically created** during the model training process.

Once created:

* `model.pkl` stores the trained **Random Forest model**
* `pipeline.pkl` stores the **data preprocessing pipeline**

---

## 📊 Dataset Details

The project uses the **California Housing Dataset**, originally from the 1990 U.S. Census.
Each record represents a housing district in California with its demographic and geographical details.

| Feature                         | Description                                       |
| :------------------------------ | :------------------------------------------------ |
| `longitude`, `latitude`         | Geographic coordinates                            |
| `housing_median_age`            | Median age of houses in the district              |
| `total_rooms`, `total_bedrooms` | Number of rooms/bedrooms per block                |
| `population`, `households`      | Population and household count                    |
| `median_income`                 | Median income of households                       |
| `ocean_proximity`               | Distance from ocean (`INLAND`, `<1H OCEAN`, etc.) |
| `median_house_value`            | **Target variable** — predicted house price       |

---

## ⚙️ How It Works

### 🧩 1. Data Preprocessing

* Handles **missing values** using `SimpleImputer` (median strategy).
* Scales numeric features using `StandardScaler`.
* Encodes categorical data (`ocean_proximity`) with `OneHotEncoder`.
* Combines everything in a `ColumnTransformer` for a **unified pipeline**.

### 🧠 2. Model Training

* Algorithm: **Random Forest Regressor** (`scikit-learn`)
* Performs **stratified sampling** based on income categories for balanced data splits.
* Saves trained artifacts:

  * `model.pkl` → trained ML model
  * `pipeline.pkl` → preprocessing pipeline

### 🔄 3. Inference (Prediction Phase)

* On subsequent runs, the script **detects existing models** and loads them automatically.
* Reads `input.csv` (test features).
* Applies preprocessing and predicts `median_house_value`.
* Saves predictions to `output.csv`.

---

## 🧠 Technologies Used

| Category          | Tools / Libraries |
| :---------------- | :---------------- |
| Language          | Python 3          |
| Data Handling     | `pandas`, `numpy` |
| ML Pipeline       | `scikit-learn`    |
| Model Persistence | `joblib`          |

---

## 🧭 How to Run

### 🔹 Step 1: Setup

Place your dataset file named **`housing.csv`** in the same directory as `main.py`.

### 🔹 Step 2: Train the Model (First Run)

```bash
python main.py
```

✅ This will:

* Train a new model using `housing.csv`
* Save:

  * `model.pkl` → Trained Random Forest model
  * `pipeline.pkl` → Preprocessing pipeline
* Create:

  * `input.csv` → Test features (for predictions)
  * `tocompareoutput.csv` → Reference test data

### 🔹 Step 3: Predict (Subsequent Runs)

```bash
python main.py
```

✅ This will:

* Automatically load existing `model.pkl` and `pipeline.pkl`
* Read `input.csv`
* Generate predictions saved in `output.csv`

---

## 📂 Project Structure

```
📦 California-Housing-Price-Prediction
├── housing.csv                # Original dataset
├── main.py                    # Main ML script
├── input.csv                  # Test features (auto-generated)
├── output.csv                 # Predictions (auto-generated)
├── tocompareoutput.csv        # Actual test data for comparison
├── model.pkl                  # (Auto-created) Trained ML model
└── pipeline.pkl               # (Auto-created) Preprocessing pipeline
```

---

## 📈 Example Output

| longitude | latitude | median_income | ocean_proximity | median_house_value |
| --------- | -------- | ------------- | --------------- | ------------------ |
| -122.23   | 37.88    | 8.3252        | NEAR BAY        | 452600             |
| -118.32   | 34.06    | 4.2561        | INLAND          | 210500             |
| -121.45   | 38.57    | 2.7890        | NEAR OCEAN      | 182300             |

---

## 💡 Key Highlights

✅ Full ML workflow: training → saving → inference
✅ Uses **Stratified Sampling** for fair data splitting
✅ Automatically creates all required files
✅ Reproducible and scalable

---

## 👨‍💻 Author

**Pavan Gowda**
📍 Data & AI Enthusiast | Exploring Real-World Machine Learning Solutions
🔗 [GitHub](#) • [LinkedIn](#)

---

> 🧠 *"Data is powerful — but it’s what you do with it that defines its value."*
