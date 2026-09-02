# Technical Description: Parkinson's Disease Detection System

## System Overview
The **Parkinson's Disease Detection System** is an exploratory machine learning pipeline designed to predict Parkinson's disease diagnosis from voice recordings. The system processes biomedical voice measurements—capturing vocal frequency variations, jitter, shimmer, noise ratios, and nonlinear acoustic dynamics—to accurately classify patients into Healthy vs. Parkinson's categories.

---

## Technical Specifications

### Data Processing & Feature Engineering
- **Input Corpus**: 195 voice recordings with 24 attributes (22 continuous acoustic features, 1 identifier, 1 binary target).
- **Data Cleanliness**: Zero missing/null values across all records.
- **Identifier Removal**: Subject name column (`name`) dropped prior to feature matrix generation.
- **Train/Test Splitting**: Stratified splitting via `train_test_split(random_state=42)` for repeatable evaluations.

### Acoustic Feature Dictionary
1. `MDVP:Fo(Hz)` - Average vocal fundamental frequency.
2. `MDVP:Fhi(Hz)` - Maximum vocal fundamental frequency.
3. `MDVP:Flo(Hz)` - Minimum vocal fundamental frequency.
4. `MDVP:Jitter(%)`, `MDVP:Jitter(Abs)`, `MDVP:RAP`, `MDVP:PPQ`, `Jitter:DDP` - Measures of multidimensional frequency variation (jitter).
5. `MDVP:Shimmer`, `MDVP:Shimmer(dB)`, `Shimmer:APQ3`, `Shimmer:APQ5`, `MDVP:APQ`, `Shimmer:DDA` - Measures of amplitude variation (shimmer).
6. `NHR`, `HNR` - Ratios of noise-to-tonal / tonal-to-noise components in the voice.
7. `RPDE` - Recurrence Period Density Entropy.
8. `DFA` - Detrended Fluctuation Analysis signal fractal exponent.
9. `spread1`, `spread2`, `PPE` - Fundamental frequency variation measures (Pitch Period Entropy).

---

## Machine Learning Pipeline

### Baseline Classifiers
1. **Logistic Regression**: Linear baseline classification model.
2. **Support Vector Classifier (SVC)**: Kernel-based margin classifier.
3. **Random Forest Classifier**: Ensemble decision tree classifier.

### Hyperparameter Optimization (`GridSearchCV`)
Grid search hyperparameter tuning was conducted across the following search space:
- `n_estimators`: `[100, 200, 300]`
- `max_depth`: `[4, 8, 12]`
- `min_samples_split`: `[2, 5, 10]`
- `max_features`: `"sqrt"`

**Optimal Parameters**:
```python
RandomForestClassifier(
    max_depth=12,
    max_features="sqrt",
    min_samples_split=2,
    n_estimators=100
)
```

---

## Future Scope & Enhancements
- Integration of modern web user interfaces (Streamlit / Gradio) for real-time audio file uploads.
- Audio signal processing (e.g., Librosa) to extract pitch & jitter directly from `.wav` raw audio recordings.
- Model persistence via `joblib` or `pickle` for instant deployment.
