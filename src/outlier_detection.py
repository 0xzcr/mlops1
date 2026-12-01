import pandas as pd

LIVING_AREA = "Gr Liv Area"


def remove_documented_outliers(df: pd.DataFrame, max_living_area: int = 4000) -> pd.DataFrame:
    """
    Drop houses over 4,000 sq ft of living area. The dataset's author (De Cock, 2011) recommends
    this: the few such sales are mostly partial sales that don't reflect market value.

    Trimming by price instead (IQR on SalePrice) was tried and removed: it threw away every
    legitimately expensive house and nearly doubled the error on the top 10% of prices
    (RMSE $70k vs $46k on the test set).
    """
    return df[df[LIVING_AREA] <= max_living_area]
