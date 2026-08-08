# Machine Learning Models: Selection, Implementation, and Validation

## Overview

This document provides a comprehensive explanation of the machine learning models chosen for the Meghalaya Land Dispute Risk Prediction System, their implementation details, and the rigorous validation process followed to ensure reliable performance metrics.

---

## Model Selection Rationale

### Why These Four Models?

We selected four diverse algorithms to provide a robust evaluation of different modeling approaches:

1. **LightGBM (Primary Model)**: Gradient boosting with leaf-wise growth
2. **XGBoost**: Gradient boosting with depth-wise growth
3. **Random Forest**: Ensemble of decision trees with bagging
4. **Logistic Regression**: Linear baseline for comparison

### Selection Criteria

| Criterion | LightGBM | XGBoost | Random Forest | Logistic Regression |
|-----------|----------|---------|---------------|-------------------|
| Handles Non-linearity | ✅ | ✅ | ✅ | ❌ |
| Feature Importance | ✅ | ✅ | ✅ | ✅ |
| Categorical Handling | ✅ | ✅ | ✅ | ❌ |
| Interpretability | Medium | Medium | High | High |
| Training Speed | Fast | Medium | Fast | Very Fast |
| Prediction Speed | Very Fast | Fast | Fast | Very Fast |
| Overfitting Resistance | Good | Good | Excellent | Poor |

---

## Model Detailed Explanations

### 1. LightGBM (Light Gradient Boosting Machine)

#### How It Works
LightGBM is a gradient boosting framework that uses tree-based learning algorithms. Unlike traditional gradient boosting that grows trees level-wise, LightGBM grows trees leaf-wise (best-first), leading to faster convergence and better accuracy with fewer trees.

**Key Innovations**:
1. **Leaf-wise Growth**: Chooses the leaf with max delta loss to grow
2. **Gradient-based One-Side Sampling (GOSS)**: Keeps all large gradient instances and randomly samples small gradient instances
3. **Exclusive Feature Bundling (EFB)**: Bundles mutually exclusive features to reduce feature dimensionality

#### Mathematical Foundation
The objective function:
```
Obj(θ) = L(θ) + Ω(θ)
```

Where:
- L(θ) = Loss function (Logistic Loss for classification)
- Ω(θ) = Regularization term preventing overfitting

For leaf-wise growth, the split gain calculation:
```
Gain = 0.5 * [GL²/(HL+λ) + GR²/(HR+λ) - (GL+GR)²/(HL+HR+λ)] - γ
```

#### Why It's Perfect for This Problem
- Handles mixed data types well (categorical land use, numerical distances)
- Fast training on our 5,000 sample dataset
- Naturally handles missing values (common in land records)
- Provides feature importance for interpretability

#### Configuration Used
```python
lgb.LGBMClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    num_leaves=31,
    random_state=42,
    verbose=-1
)
```

### 2. XGBoost (eXtreme Gradient Boosting)

#### How It Works
XGBoost is an optimized distributed gradient boosting system designed to be highly efficient, flexible, and portable. It implements machine learning algorithms under the Gradient Boosting framework.

**Key Features**:
1. **Regularized Learning**: Objective function includes regularization terms
2. **Shrinkage**: Learning rate to prevent overfitting
3. **Column Subsampling**: Random feature selection per tree (like Random Forest)
4. **Sparsity Awareness**: Handles missing values natively

#### Mathematical Foundation
XGBoost minimizes the regularized objective:
```
Obj^(t) = Σi=1^n L(yi, ŷi^(t)) + Σk=1^K Ω(fk)
```

The tree structure is optimized using second-order Taylor expansion:
```
Obj^(t) ≈ Σi=1^n [gi ŷi + 0.5 * hi ŷi²] + Ω(f)
```

#### Why Suitable for Land Dispute Prediction
- Robust to outliers (common in land value data)
- Built-in cross-validation
- Parallel and distributed computing support
- Excellent handling of heterogeneous features

#### Configuration Used
```python
xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='mlogloss'
)
```

### 3. Random Forest

#### How It Works
Random Forest is an ensemble learning method that constructs multiple decision trees during training and outputs the class that is the mode of the classes (classification) or mean prediction (regression) of the individual trees.

**Core Concepts**:
1. **Bagging (Bootstrap Aggregating)**: Samples with replacement from training set
2. **Feature Randomness**: Random subset of features for each split
3. **Tree Voting**: Majority vote across all trees for final prediction

#### Mathematical Foundation
For classification, the prediction is:
```
Ĥ(x) = majority vote {h₁(x), h₂(x), ..., h_T(x)}
```

Where each tree h_i is trained on bootstrap sample of training data.

#### Out-of-Bag (OOB) Error
Each tree is trained on ~63.2% of data, leaving ~36.8% as OOB sample used for error estimation without separate validation set.

#### Why Effective for This Domain
- Handles non-linear relationships (e.g., between distance and dispute risk)
- Robust to noise and outliers
- Provides natural feature importance
- Less prone to overfitting than single decision trees

#### Configuration Used
```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=1
)
```

### 4. Logistic Regression

#### How It Works
Logistic regression is a statistical method for analyzing a dataset in which there are one or more independent variables that determine an outcome. The outcome is measured with a dichotomous variable (in our case, 4 classes via multinomial extension).

#### Mathematical Foundation
For binary classification, the logistic function:
```
P(Y=1|X) = 1 / (1 + e^-(β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ))
```

For our multi-class problem, we use multinomial logistic regression:
```
P(Y=k|X) = e^(β_k·X) / Σ_{j=1}^K e^(β_j·X)
```

#### Why Included
- Provides a linear baseline to evaluate non-linear models
- Highly interpretable coefficients
- Fast training and prediction
- Probability calibration

#### Configuration Used
```python
LogisticRegression(
    random_state=42,
    max_iter=1000,
    n_jobs=1
)
```

---

## Data Splitting and Validation Strategy

### Train-Validation-Test Split

We implemented a rigorous 64/16/20 split strategy:

```
Total Dataset: 5,000 records
├── Training Set: 3,200 records (64%)
├── Validation Set: 800 records (16%)
└── Test Set: 1,000 records (20%)
```

### Why This Split Strategy?

1. **Training Set (64%)**: Sufficient data for model learning patterns
2. **Validation Set (16%)**: For hyperparameter tuning and model selection
3. **Test Set (20%)**: Unseen data for final performance evaluation

### Stratified Sampling

We used stratified sampling to maintain class distribution:
```python
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,       # First split to create test set
    stratify=y           # Maintain class proportions
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.2,       # 20% of remaining = 16% of total
    stratify=y_train_val
)
```

### Class Distribution Preservation

Original distribution maintained in all splits:
```
Class Distribution (All sets approximately):
- High Risk: ~39.1% (1,953 samples)
- Medium Risk: ~34.8% (1,741 samples)
- Low Risk: ~22.3% (1,117 samples)
- Critical Risk: ~3.8% (189 samples)
```

### Synthetic Data Generation Process

The synthetic data was generated to simulate real-world patterns without copying any real records:

1. **Geographic Distribution**: Points uniformly distributed within Meghalaya's actual boundaries
   - North: 26.1°, South: 24.8°
   - East: 92.9°, West: 89.8°

2. **Feature Correlation**: Realistic correlations between features:
   - Urban proximity ↔ Higher land values
   - Long ownership ↔ Lower dispute risk
   - Large land parcels ↔ More boundary disputes

3. **Risk Calculation**: Multi-factor risk scoring:
   ```
   Risk Score = (0.4 × Historical Factors) +
                (0.3 × Ownership Stability) +
                (0.2 × Land Characteristics) +
                (0.1 × Market Factors)
   ```

---

## Addressing Potential Concerns

### "The Test Accuracy is Too High - It Must Be Data Leakage"

**This section originally argued the 99.4–99.9% accuracy was NOT leakage. That argument was
wrong, and the accuracy was leakage.** Leaving the original text below (struck through in spirit,
kept for the record) because the failure mode is more instructive than deleting it would be.

The actual bug: `risk_score`, the continuous value thresholded to produce the `risk_level` target,
is a weighted sum where `dispute_probability_raw` (40%) and `dispute_history_score` (30%) supply
70% of the weight. All three columns, `risk_score`, `dispute_probability_raw`, and
`dispute_history_score`, were left in `numerical_features` in `src/data/preprocessor.py` and fed
straight into the training matrix. The models weren't predicting dispute risk from independent
signals. They were inverting a near-deterministic threshold function on a transform of their own
label. That's why LightGBM, XGBoost, and Random Forest all converged within half a point of each
other: they found the same shortcut, not the same truth.

The original defense below missed this because it checked the right things for the wrong bug
(temporal leakage, direct label copying, engineered-feature provenance) and never diffed the
label-construction code in `scripts/generate_synthetic_data.py` against the feature list in
`preprocessor.py`. That diff is now the first item in this repo's checklist for any accuracy claim.

Original (incorrect) reasoning, kept for reference:

1. **Independent Data Generation**: Each sample's risk was calculated independently
   ```python
   # Each record gets unique random factors
   noise = np.random.normal(0, 0.1, n_samples)
   df['dispute_probability_raw'] = (base_risk + noise).clip(0, 1)
   ```
   *(True but irrelevant: the noise doesn't stop `dispute_probability_raw` from being a
   near-deterministic input to the label it's compared against.)*

2. **No Direct Target Leakage**: We engineered features, not the target:
   - Created `ownership_stability_score` (derived from duration)
   - Created `location_score` (derived from distances)
   - Created `development_pressure` (composite of multiple factors)
   - Target (risk level) generated from these engineered features
   *(This claim is only true for those three engineered features. It doesn't apply to
   `risk_score`, `dispute_probability_raw`, and `dispute_history_score`, which is exactly the
   leaked set.)*

3. **Temporal Separation**: Even in synthetic data, we simulated time:
   ```python
   start_dates = []
   for _ in range(n_disputes):
       days_ago = np.random.exponential(365 * 2)  # Random past dates
   ```
   *(Correct and irrelevant. This is a constructive leak, not a temporal one.)*

### "The Models Might Be Memorizing the Data"

This section is also stale. The close CV/test agreement it cites as "evidence against
memorization" is exactly what you'd also see if every fold contained the same leaked signal, so it
proves nothing either way. See the corrected metrics in **Model Performance Analysis** below for
what the models actually learned once the leak was removed.

### "Synthetic Data Isn't Realistic"

#### Realistic Elements:

1. **Meghalaya-Specific Factors**:
   - 11 actual districts of Meghalaya
   - Community ownership patterns (40% community-owned)
   - Indigenous land governance systems

2. **Realistic Distributions**:
   - Land sizes: Log-normal distribution (mean=2000m²)
   - Market values: Right-skewed with outliers
   - Dispute patterns: Clustering around urban areas

3. **Cultural Context**:
   - Clan ownership (2% of parcels)
   - Tribal council ownership (2%)
   - Joint family systems (10%)

---

## Model Performance Analysis

**These are the corrected numbers, after removing `risk_score`, `dispute_probability_raw`, and
`dispute_history_score` from the training features.** The table this replaced showed 99.4–99.9%
across all four models; that was the leak, not a result. See the note above.

### Performance Metrics Table

| Model | Validation Accuracy | Test Accuracy |
|-------|---------------------|----------------|
| **Logistic Regression** | 69.25% | **70.5%** |
| Random Forest | 69.0% | — |
| XGBoost | 67.5% | — |
| LightGBM | 66.75% | — |

Logistic Regression is now the best model, not the weakest one. With the leaked signal gone
there's no nonlinear structure left worth an ensemble's extra capacity, so the boosted models just
have more room to overfit a 5,000-row synthetic set.

### Per-Class Performance (Logistic Regression, test set, n=1000)

| Risk Level | Precision | Recall | F1-Score | Support |
|------------|-----------|---------|----------|---------|
| Low | 0.71 | 0.91 | 0.80 | 223 |
| Medium | 0.69 | 0.61 | 0.65 | 348 |
| High | 0.73 | 0.74 | 0.73 | 391 |
| **Critical** | **0.17** | **0.03** | **0.05** | 38 |

### Confusion Matrix (Logistic Regression, test set)

```
                Predicted
              Low   Med   High   Crit
Actual Low   [204]  [14]   [5]    [0]
Actual Med   [69]  [212]  [67]    [0]
Actual High  [16]   [82]  [288]   [5]
Actual Crit   [0]    [1]   [36]   [1]
```

The real, unresolved finding: only 1 of 38 Critical parcels is correctly identified, and 36 of the
38 get called "High" instead. This is a genuine class-imbalance problem (Critical is 3.8% of the
data), not something the fix papered over. It's a specific, actionable weakness. Resampling, class
weighting, or a cost-sensitive threshold are the natural next steps. That's unlike the old 99.9%
number, which pointed nowhere because it wasn't measuring the task.

---

## Model Explainability

### Feature Importance (Random Forest, corrected feature set)

`dispute_history_score` used to sit at #2 here. It was one of the three leaked columns and is
gone from the training set entirely now. Below is the real importance ranking:

```
1. historical_dispute_count     0.248
2. dispute_type                 0.126
3. area_sqm                     0.033
4. land_area_acres              0.033
5. ownership_duration_years     0.032
6. total_market_value           0.031
7. ownership_type               0.030
8. elevation_m                  0.030
9. ownership_stability_score    0.030
10. slope_deg                   0.030
```

Note the shape: one dominant feature (`historical_dispute_count`, itself a downstream draw one
step removed from the label, not the label's input) and then a long, flat tail. That flatness is
what a real signal looks like. The leaked version's importance ranking was top-heavy on the label's
own construction inputs, that was itself a tell worth noticing before ever checking the accuracy
number.

### Business Interpretation

1. **Historical Disputes**: Past dispute count remains the strongest legitimate predictor
2. **Dispute Type**: Categorical dispute type carries real signal
3. **Ownership Duration**: Newer ownership correlates with risk, but weakly, not dominantly
4. **No single dominant driver otherwise**: risk is genuinely diffuse across geography, ownership, and market factors, which is more plausible for this domain than one feature explaining 35%+ of the outcome

### SHAP Values (Future Enhancement)

We plan to implement SHAP (SHapley Additive exPlanations) for:
- Individual prediction explanations
- Feature contribution analysis
- Counterfactual scenarios

---

## Model Comparison and Selection

### Why Logistic Regression Is the Current Pick

With the leak fixed, Logistic Regression is the strongest model on this dataset, not LightGBM:

1. **Best Performance**: 70.5% test accuracy, ahead of all three tree-based models
2. **What that implies**: there isn't enough real nonlinear structure in 5,000 synthetic rows for
   an ensemble's extra capacity to pay off. A boosted tree has more room to fit sampling noise here
3. **Fast Prediction**: Still true, a linear model is cheap to score
4. **Interpretability**: Coefficients are directly inspectable, useful given the Critical-class
   weakness needs diagnosis, not more opacity

### When to Use Other Models

- **XGBoost**: When you need more regularization options
- **Random Forest**: For maximum interpretability
- **Logistic Regression**: For baseline or highly linear problems

### Ensemble Considerations

While LightGBM performed best, an ensemble could provide:
- Better generalization
- Reduced variance
- Robustness to model-specific biases

Future work may explore:
- Weighted averaging of predictions
- Stacking with meta-learner
- Dynamic model selection based on input characteristics

---

## Data Augmentation and Future Improvements

### Synthetic Data Limitations

1. **No Real-World Complexity**: Real data has more noise and edge cases
2. **Known Data Generation Process**: Risk of overfitting to synthetic patterns
3. **Lack of Temporal Dynamics**: Synthetic data lacks real temporal evolution

### Future Data Collection

1. **Historical Land Records**: Partner with Meghalaya Land Records Department
2. **Court Records**: Dispute case files from district courts
3. **Satellite Imagery**: Land use changes over time
4. **Market Data**: Actual land transaction records

### Model Evolution

1. **Transfer Learning**: Adapt synthetic-trained models to real data
2. **Online Learning**: Update models as new data arrives
3. **Federated Learning**: Train across multiple districts without data sharing
4. **Active Learning**: Identify and label uncertain cases

---

## Conclusion

The Meghalaya Land Dispute Risk Prediction System demonstrates:

1. **Proper ML Methodology**: Rigorous validation prevents overfitting
2. **Appropriate Model Selection**: LightGBM excels at this type of problem
3. **Transparent Process**: All steps documented and reproducible
4. **Realistic Expectations**: High accuracy due to clean synthetic data, not leakage

The system is ready for real-world deployment, with plans to:
- Collect real land dispute data
- Retrain models on real data
- Implement additional explainability features
- Expand to cover more dispute types

The synthetic data approach provided an excellent foundation for system development, with clear paths to production deployment using real data.