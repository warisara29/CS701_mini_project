# CS701 Mini Project: Imputation for Categorical Data

## รายละเอียดโปรเจกต์

โปรเจกต์นี้เปรียบเทียบวิธีการ Imputation 3 วิธีบนชุดข้อมูล Heart Disease ที่มีข้อมูลสูญหายในอัตราต่าง ๆ (5%, 10%, 15%, 20%, 30%, 40%, 50%) โดยใช้กลไก MCAR (Missing Completely at Random)

อ้างอิงจาก: Memon et al. (2023) "A comparison of imputation methods for categorical data" — Informatics in Medicine Unlocked

## วิธีการเปรียบเทียบ (ตาม Paper)

### แนวทางที่ 1: Precision Score
- วัดสัดส่วนของค่าที่ Impute ได้ถูกต้องเทียบกับค่าจริง
- ยิ่ง Precision Score สูง ยิ่งดี

### แนวทางที่ 2: Prediction Accuracy ใน 4 Classifiers
- แบ่งข้อมูลเป็น Training (75%) และ Testing (25%)
- Inject missing data เฉพาะใน Training set
- Train Classifier ด้วย 10-fold Cross Validation
- วัดผลด้วย AUC (Area Under ROC Curve) บน Testing set
- Classifier 4 ตัว:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - Naïve Bayes

### สถิติที่ใช้เปรียบเทียบ
- **Kendall's W test** — ทดสอบความสม่ำเสมอของ ranking ของวิธี Imputation ข้ามทุกอัตรา missing data

## การแบ่งงาน

| สมาชิก | วิธีการ | ไฟล์สคริปต์ | ไฟล์ Colab |
|---------|---------|-------------|------------|
| คนที่ 1 | KNN Imputation | `scripts/impute_knn.py` | `scripts/imputation_knn_colab.ipynb` |
| คนที่ 2 | MICE Imputation | `scripts/impute_mice.py` | `scripts/imputation_mice_colab.ipynb` |
| คนที่ 3 | SHD Imputation | `scripts/impute_shd.py` | `scripts/imputation_shd_colab.ipynb` |

## สิ่งที่แต่ละคนต้องทำ

### ขั้นตอนที่ 1: Impute ข้อมูล
1. โหลดข้อมูลที่มี missing data ทุกอัตรา (5%-50%) จาก `data/missing_data/`
2. เขียนโค้ด Imputation ตามวิธีของตัวเอง (KNN / MICE / SHD)
3. บันทึกข้อมูลที่ Impute แล้วลง `data/imputed_data/<method>/`

### ขั้นตอนที่ 2: วัดความแม่นยำของการ Impute (Precision Score)
- เอาข้อมูลที่ Impute แล้ว **เทียบกับค่าจริง** ใน `data/train/heart_train.csv`
- ดูเฉพาะช่องที่เคยเป็น NaN ว่า Impute กลับมาตรงกับค่าจริงกี่ช่อง
- **Precision Score = จำนวนที่ Impute ถูก / จำนวนที่ Impute ทั้งหมด**
- เช่น มี 100 ช่องที่หายไป Impute ถูก 82 ช่อง → Precision = 0.82

### ขั้นตอนที่ 3: ทดสอบกับ 4 Classifiers
- เอาข้อมูลที่ Impute แล้วไป **Train โมเดล** ด้วย **10-fold Cross Validation**
- แล้ว **ทำนายบน Testing set** (`data/test/heart_test.csv`) วัดผลด้วย **AUC**
- Classifier 4 ตัว:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - Naïve Bayes
- ทำทุกอัตรา missing data (5%-50%) → ได้ตาราง AUC ของแต่ละ Classifier x แต่ละอัตรา

### ขั้นตอนที่ 4: เปรียบเทียบผลด้วย Kendall's W test
- จัด ranking ของวิธี Imputation ในแต่ละอัตรา missing data
- ใช้ **Kendall's W test** ทดสอบว่า ranking สม่ำเสมอข้ามทุกอัตราหรือไม่
- W ใกล้ 1 = ranking สม่ำเสมอ, W ใกล้ 0 = ranking ไม่สม่ำเสมอ

### ขั้นตอนที่ 5: บันทึกผลลัพธ์
- ตาราง Precision Score, ตาราง AUC, กราฟเปรียบเทียบ → ลงโฟลเดอร์ `results/`

## โครงสร้างโปรเจกต์

```
CS701_mini_project/
├── data/
│   ├── original/                    # ข้อมูลต้นฉบับ
│   │   └── heart.csv
│   ├── train/                       # Training set (75%)
│   │   └── heart_train.csv
│   ├── test/                        # Testing set (25%) — ใช้ชุดเดียวกันทุกคน
│   │   └── heart_test.csv
│   ├── missing_data/                # Training set ที่ inject MCAR missing data
│   │   ├── heart_missing_5pct.csv
│   │   ├── heart_missing_10pct.csv
│   │   ├── heart_missing_15pct.csv
│   │   ├── heart_missing_20pct.csv
│   │   ├── heart_missing_30pct.csv
│   │   ├── heart_missing_40pct.csv
│   │   └── heart_missing_50pct.csv
│   └── imputed_data_results/        # ข้อมูลที่ Impute แล้ว
│       ├── knn/
│       ├── mice/
│       └── shd/
├── results/
│   ├── figures/                     # กราฟเปรียบเทียบ
│   └── tables/                      # ตาราง Precision Score, AUC
├── scripts/
│   ├── generate_missing_data.py     # สร้าง train/test split + inject missing data
│   ├── impute_knn.py
│   ├── impute_mice.py
│   ├── impute_shd.py
│   ├── imputation_knn_colab.ipynb
│   ├── imputation_mice_colab.ipynb
│   └── imputation_shd_colab.ipynb
└── imputation_for_categorical_data.pdf  # Paper อ้างอิง
```
