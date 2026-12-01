import pandas as pd

from src.core.exceptions import DataPreparationError
from src.schemas.feature_vector_churn import FeatureVectorChurn


def prepare_user_features(model, row: FeatureVectorChurn | list[FeatureVectorChurn]):
    if isinstance(row, FeatureVectorChurn):
        data = [row]
    else:
        data = row

    df = pd.DataFrame([row.model_dump() for row in data])

    expected_features = list(model.feature_names_in_)
    actual_features = list(df.columns)

    missing = set(expected_features) - set(actual_features)
    extra = set(actual_features) - set(expected_features)

    if missing or extra:
        raise DataPreparationError(
            message="Feature mismatch",
            details={
                "expected_count": len(expected_features),
                "actual_count": len(actual_features),
                "missing": sorted(missing),
                "extra": sorted(extra),
            },
        )

    return df[expected_features]
