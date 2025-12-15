# Street-View Geolocation with Scene Features & Geography-Motivated Constraints

This project predicts GPS coordinates (latitude/longitude) from street-view images using a regression model. We systematically evaluate the impact of **data augmentation**, **model depth (ResNet-18 vs. ResNet-50)**, **pretraining domain (ImageNet vs. Places365)**, and two **geography-motivated constraint losses (Consistency / Geo-aware Haversine)** on localization performance measured by RMSE (meters).

---

## 1. Dataset
The dataset consists of street-view images paired with GPS labels and is split into:
- **Train / Val / Test = 70% / 15% / 15%**
- Continuous targets: `Latitude`, `Longitude`
- Targets are standardized as:
  $$y_{\text{norm}} = (y - \mu) / \sigma$$
  where $\mu, \sigma$ are computed **only from the training split** and reused for val/test.

> **Important:** The **test set is used only once** for final reporting to avoid test leakage.

---

## 2. Baseline Model
- Backbone: **ResNet-18 / ResNet-50**
- Pretrained weights: **ImageNet** or **Places365**
- Replace the classifier head with a **2D regression head** (predicting standardized lat/lon)
- Primary metric: **RMSE (meters)** on validation/test

---

## 3. Training Setup

### 3.1 Data Augmentation
During training, we apply random crop/flip/color jitter/perspective transforms to reduce overfitting and improve generalization.

### 3.2 Optimization
- Unified training framework and hyperparameters (LR, batch size, epochs, etc.)
- Save the **best checkpoint** based on **validation RMSE**

---

## 4. Geography-Motivated Losses
On top of standard MSE, we introduce two additional geography-motivated terms:

$$L_{\text{total}} = L_{\text{MSE}} + \lambda_1 L_{\text{consistency}} + \lambda_2 L_{\text{geo}}$$

### 4.1 Consistency Loss
Motivation: images captured at the same physical location (same group) should yield concentrated predictions.

$$L_{\text{consistency}}=\frac{1}{N}\sum_{i=1}^{N}\left\|\hat{y}_i-\bar{y}\right\|_2$$

where $\bar{y}$ denotes the mean prediction within the group.

### 4.2 Geo-aware Loss (Haversine)
Motivation: optimize error directly in **physical distance (meters)**.
We de-standardize predictions back to latitude/longitude and compute the great-circle distance using the Haversine formula as the loss.

---

## 5. Evaluation Protocol (Validation vs. Test)

- **Model selection and comparison: use Validation RMSE**
  - Compare different backbones / pretraining / loss configurations using validation only
  - Save the “best checkpoint” (lowest validation RMSE)

- **Final reporting: run the Test set only for the final best model**
  - The test set should remain untouched during model selection
  - Avoid repeatedly testing multiple models and choosing the winner based on test performance (**test leakage**)

---

## 6. Experiments (Grouped Ablations)
We use a progressive ablation strategy (Groups 1–7):

- **Group 1**: Data augmentation impact  
- **Group 2**: Model depth (ResNet-18 vs. ResNet-50) under ImageNet pretraining  
- **Group 3**: ImageNet + constraint losses (MSE / +Consis / +Geo / +Both)  
- **Group 4**: Places365 baseline (ResNet-18 vs. ResNet-50)  
- **Group 5**: Places365 + consistency loss  
- **Group 6**: Places365 + geo-aware (Haversine) loss  
- **Group 7**: Places365 + dual constraints (Consis + Geo)

### Figure 1: Grouped Validation RMSE Curves (Groups 1–7)
<img width="100%" alt="combined_3x3" src="https://github.com/user-attachments/assets/444460f9-9189-4022-af19-587809de10af" />

### Figure 2: Best RMSE Summary (ImageNet vs. Places365)
<img width="100%" alt="Final_Summary_Comparison" src="https://github.com/user-attachments/assets/775f118c-1137-4abf-9616-94fae54bcbb5" />

---

## 7. How to Run

This project is primarily run via a Jupyter Notebook (Colab or local).

### Step 1: Build DataLoaders
* Create `train_loader`, `val_loader`.
* Add `test_loader` using the **same transform as validation** (no augmentation).

### Step 2: Train and save the best checkpoint (based on validation RMSE)
* Evaluate validation RMSE each epoch.
* Save `best_model_*.pth` whenever validation improves.

### Step 3: Load the best checkpoint and evaluate on Test (final only)
After training (or once the final best model is decided):
* `load_state_dict(best_model_path)`
* Compute `val_rmse` (optional sanity check).
* Compute `test_rmse` (final score).

---

## 8. Key Results (Brief Summary)

* **Data augmentation is necessary**: the no-augmentation baseline shows clear overfitting and much worse RMSE.
* Switching pretraining domain (ImageNet $\to$ Places365) does **not** automatically improve performance.
* Places365 becomes more beneficial when combined with geography-motivated constraints.
* Under the current setup, **Places365 + Consistency Loss** typically achieves the best validation RMSE (see the summary bar chart).

---

## 9. Limitations

* The loss weights $\lambda_1, \lambda_2$ are not exhaustively tuned; dual constraints may need better balancing.
* Consistency regularization depends on the quality of group definitions; noisy groups can weaken the effect.
* RMSE alone may miss important behaviors (e.g., error distribution tails or location-specific failure cases).

---

## 10. Improvements / Next Steps

* Perform systematic hyperparameter search for $\lambda_1, \lambda_2$ and optimization settings.
* Try stronger schedulers (cosine decay, warmup) and longer training for deeper backbones.
* Add richer analysis: error histograms, stratified evaluation (e.g., by weather), and qualitative failure-case visualization.
* Explore stronger backbones (e.g., ConvNeXt, ViT) and more principled geodesic objectives.
  
