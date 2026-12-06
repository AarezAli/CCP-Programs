import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

folder = Path(__file__).resolve().parent

cols = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week", "native-country",
    "income"
]

def show(title, data):
    print(f"\n===== {title} =====\n{data}")

# Load dataset
df = pd.read_csv(
    folder / "adult.csv",
    names=cols,
    skipinitialspace=True,
    na_values="?"
)

show("ORIGINAL DATASET", df.head())
show("ORIGINAL DATASET SIZE", df.shape)

print("\n===== DATASET INFORMATION =====")
df.info()

# Data preprocessing
numeric_cols = [
    "age", "fnlwgt", "education-num",
    "capital-gain", "capital-loss",
    "hours-per-week"
]

for col in cols:
    if col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    else:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace(["?", ""], pd.NA)

show("MISSING VALUES", df.isnull().sum())
show("DUPLICATE ROWS", df.duplicated().sum())

# Data cleaning
df = df.dropna().drop_duplicates()
df = df[df["income"].isin(["<=50K", ">50K"])].copy()

if df.empty:
    raise ValueError("No valid records found. Check adult.csv.")

show("CLEANED DATASET SIZE", df.shape)
show("MISSING VALUES AFTER CLEANING", df.isnull().sum())

# Descriptive statistics
show("STATISTICAL SUMMARY", df.describe())
show("INCOME DISTRIBUTION", df["income"].value_counts())
show("INCOME PERCENTAGES", df["income"].value_counts(normalize=True) * 100)

show("AVERAGE AGE BY INCOME", df.groupby("income")["age"].mean())
show("AVERAGE WORKING HOURS BY INCOME", df.groupby("income")["hours-per-week"].mean())
show("OVERALL AVERAGE AGE", df["age"].mean())

# Income transformation
df["income-numeric"] = (df["income"] == ">50K").astype(int)

def rate(col):
    return df.groupby(col)["income-numeric"].mean().sort_values(ascending=False) * 100

edu_rate = rate("education")
occ_rate = rate("occupation")

corr = df.select_dtypes("number").corr()

show("HIGH INCOME RATE BY EDUCATION", edu_rate)
show("HIGH INCOME RATE BY OCCUPATION", occ_rate)
show("CORRELATION MATRIX", corr)

# Dashboard
sns.set_theme(style="whitegrid")

fig, ax = plt.subplots(2, 3, figsize=(24, 14))

fig.suptitle(
    "Adult Census Income Analysis\nAarez Ali | 02-136252-013",
    fontsize=20,
    fontweight="bold"
)

order = ["<=50K", ">50K"]

def style(a, title, xlabel, ylabel):
    a.set(title=title, xlabel=xlabel, ylabel=ylabel)

# Income distribution
sns.countplot(
    data=df, x="income", order=order,
    color="steelblue", ax=ax[0, 0]
)

style(ax[0, 0], "Income Distribution",
      "Annual Income", "Number of Individuals")

# Age distribution
sns.histplot(
    data=df, x="age", bins=20,
    kde=True, color="steelblue", ax=ax[0, 1]
)

style(ax[0, 1], "Age Distribution",
      "Age", "Frequency")

# Working hours by income
sns.boxplot(
    data=df, x="income", y="hours-per-week",
    order=order, color="lightblue", ax=ax[0, 2]
)

style(ax[0, 2], "Working Hours by Income",
      "Annual Income", "Hours per Week")

# Education and occupation analysis
for a, s, c, t, y in [
    (ax[1, 0], edu_rate, "steelblue", "Education", "Education Level"),
    (ax[1, 1], occ_rate, "seagreen", "Occupation", "Occupation")
]:
    s.plot(kind="barh", color=c, ax=a)
    style(a, f"High Income Rate by {t}", "Percentage Earning >50K", y)
    a.invert_yaxis()

# Correlation heatmap
sns.heatmap(
    corr, annot=True, cmap="coolwarm",
    fmt=".2f", vmin=-1, vmax=1, ax=ax[1, 2]
)

ax[1, 2].set_title("Correlation Heatmap")

# Dashboard spacing
plt.tight_layout(
    rect=[0, 0, 1, 0.93],
    pad=3.0,
    h_pad=4.0,
    w_pad=4.0
)

# Save dashboard and cleaned dataset
plt.savefig(folder / "Dashboard.png", dpi=300, bbox_inches="tight")

df.to_csv(folder / "Cleaned_Adult_Income.csv", index=False)

print("\n===== ANALYSIS COMPLETED =====")
print("Dashboard.png has been saved.")
print("Cleaned_Adult_Income.csv has been saved.")

plt.show()