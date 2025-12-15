# IMG2GPS
Street-view geolocation via ResNet regression predicting lat/lon. We study augmentation, depth (R18 vs R50), and pretraining (ImageNet vs Places365), plus two constraints: within-group consistency and geo-aware Haversine loss. Select models by validation RMSE; run test set once for the final best model to avoid leakage.
