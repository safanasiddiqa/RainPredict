# RainPredict – District-Wise Daily Rainfall Prediction

## 1. Project Overview

RainPredict is a Machine Learning project developed to analyze and predict daily rainfall at the district level using historical rainfall data.

The project uses supervised and unsupervised machine learning algorithms to study rainfall patterns, estimate rainfall values and identify rainfall patterns through clustering.

## 2. Objectives

- Analyze district-wise daily rainfall data.
- Study rainfall patterns across different districts.
- Predict daily rainfall using regression algorithms.
- Compare the performance of different machine learning models.
- Group rainfall observations using K-Means clustering.
- Visualize rainfall trends and model results.

## 3. Dataset Description

The project uses daily district-wise rainfall data obtained from an official government rainfall data source.

**Dataset Source:** [National Water Data Portal – Daily Rainfall IMD](https://nwdp.nwic.gov.in/en/dataset/rainfall-daily-imd)

The dataset contains information such as:

- State
- District
- Date
- Daily Actual Rainfall
- Daily Normal Rainfall
- Rainfall Departure and Category Information

The dataset was cleaned and preprocessed before applying machine learning algorithms.

## 4. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Visual Studio Code

## 5. Machine Learning Algorithms

### 5.1 Linear Regression

Linear Regression is used to predict daily rainfall based on selected input features such as district, state, date and normal rainfall.

### 5.2 Decision Tree Regression

Decision Tree Regression is used to estimate daily rainfall by learning patterns and relationships from the dataset.

### 5.3 K-Means Clustering

K-Means is an unsupervised learning algorithm used to group rainfall observations into clusters based on rainfall-related features.

The best silhouette score obtained for K-Means clustering was **0.4971 with K = 3**.

## 6. Model Performance

The following table shows the results obtained from the regression models.

| Evaluation Metric | Linear Regression | Decision Tree |
|---|---:|---:|
| MAE | 2.6609 | 4.0330 |
| MSE | 17.7290 | 131.6557 |
| RMSE | 4.2106 | 11.4741 |
| R² Score | -0.5890 | -10.8001 |

**Note:** The negative R² scores indicate that the regression models did not perform well on the test dataset. These results are reported as obtained during the project evaluation.

## 7. Project Structure

```text
RainPredict/
│
├── data/
│   └── raw/
│       └── rainfall_districtwise_daily_imd.csv
│
├── outputs/
│   ├── all_three_algorithms_comparison.png
│   ├── rainfall_clustered_results.csv
│   └── rainpredict_model.pkl
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/safanasiddiqa/RainPredict.git
```

### Step 2: Open the project folder

```bash
cd RainPredict
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install the required libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the project

```bash
python main.py
```

## 9. Project Outputs

The project generates visualizations and results for:

- Regression model comparison
- Rainfall clustering
- Cluster analysis
- Model evaluation

The generated output files are available in the `outputs` folder.

## 10. Conclusion

RainPredict demonstrates the application of machine learning techniques for district-wise daily rainfall analysis and prediction.

Linear Regression and Decision Tree Regression were implemented for rainfall prediction, while K-Means clustering was used to identify rainfall patterns.

The project provides practical experience in data preprocessing, exploratory data analysis, supervised learning, unsupervised learning, model evaluation and data visualization.

## 11. Author

**Safana Siddiqa**

GitHub: [@safanasiddiqa](https://github.com/safanasiddiqa)

## 12. License

This project is created for academic and educational purposes.
