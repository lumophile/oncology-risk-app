import pandas as pd
import numpy as np


df_original = pd.read_excel(r"C:\Users\SANKALITA\Downloads\Data\MestastopAllPatientDataFormatted.xlsx")
# print(df_original.head())

print(df_original["HISTOLOGICAL GRADE"].value_counts())

np.random.seed(42)
n = 500

age = np.random.normal(loc=54, scale=12, size=n)  # avg age 54, std dev 12
age = np.clip(age, 25, 85)  # constrained between 25 and 85

tumor_size = np.random.normal(loc=35, scale=15, size=n)  
tumor_size =np.clip(tumor_size, 5, 100).round(1)


tumor_budding = np.random.choice(
    range(0, 25),
    n,
    p=[
        0.10, 0.10, 0.07, 0.08, 0.05,   # low (0-4):          0.40
        0.08, 0.06, 0.08, 0.05, 0.06,   # intermediate (5-9): 0.33
        0.03, 0.04, 0.02, 0.03, 0.02,   # high (10-14):       0.14
        0.02, 0.02, 0.02, 0.01, 0.01,   # high (15-19):       0.08
        0.01, 0.01, 0.01, 0.01, 0.01    # high (20-24):       0.05
    ]
)

def budding_category(count):
    if count <= 4:
        return 'low'
    elif count <= 9:
        return "intermediate"
    else:
        return "high"
    


tumor_budding_cat = np.array([budding_category(c) for c in tumor_budding])

# encoding
budding_map = {"low": 0, "intermediate": 1, "high": 2}
tumor_bud_encoded = np.array([budding_map[b] for b in tumor_budding_cat])


# low_pct = (df['tumour_budding_count'] <= 4).mean()
# int_pct = ((df['tumour_budding_count'] >= 5) & 
#            (df['tumour_budding_count'] <= 9)).mean()
# high_pct = (df['tumour_budding_count'] >= 10).mean()

# print(f"Low: {low_pct:.2f}, Intermediate: {int_pct:.2f}, High: {high_pct:.2f}")


# histological grade
histo_grades = ["Moderately differentianted", "Well differentiated", "Poorly differentiated"]

grade_probs = {"Moderately differentianted" : 0.75, "Poorly differentiated" : 0.20, "Well differentiated" : 0.05}  # according to value counts in the original data
probs = [grade_probs[g] for g in histo_grades]

histo_grade_cat = np.random.choice(histo_grades, n, p=probs)  

# encoding
histo_grade_map = {"Moderately differentianted": 1, "Well differentiated": 2, "Poorly differentiated" : 3}
histo_grade_encoded = np.array([histo_grade_map[h] for h in histo_grade_cat]) 


risk_score = 0.35 * (tumor_bud_encoded / 3) + 0.30 * (histo_grade_encoded / 3) + 0.20 * (tumor_size / 100) + 0.15 * ((age -25)/60)
noise = np.random.normal(0, 0.08, n)
metastasis = (risk_score + noise > 0.4).astype(int)


print(f"Metastatic (1):     {metastasis.sum()} patients ({metastasis.mean()*100:.1f}%)")
print(f"Non-metastatic (0): {(1-metastasis).sum()} patients ({(1-metastasis).mean()*100:.1f}%)")


# creating new dataset
df = pd.DataFrame({
    "Age" : age,
    "Tumor size mm" : tumor_size,
    "Histological grade" : histo_grade_cat,
    "Histological grade encoded" : histo_grade_encoded,
    "Tumor budding" : tumor_budding_cat,
    "Tumor budding encoded" : tumor_bud_encoded,
    "Met status" : metastasis

})

print(df.head())
print(df.shape)


df.to_csv('./synthetic_data.csv', index=False)
print(f"Generated {n} synthetic patients")
print(f"Metastatic: {metastasis.sum()} | Non-metastatic: {(1-metastasis).sum()}")
print(df.describe())



