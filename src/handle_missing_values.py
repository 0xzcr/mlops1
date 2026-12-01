from abc import ABC, abstractmethod

import pandas as pd


# strategy pattern, like the ingestors: pick how missing values are handled
class MissingValueStrategy(ABC):
    @abstractmethod
    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        pass


class DropMostlyEmptyColumns(MissingValueStrategy):
    """Drop columns that are mostly empty (Pool QC, Alley, Fence, ...); they carry little signal."""

    def __init__(self, max_missing_fraction: float = 0.5):
        self.max_missing_fraction = max_missing_fraction

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        keep = df.columns[df.isna().mean() <= self.max_missing_fraction]
        return df[keep]


class FillMissingValues(MissingValueStrategy):
    """Numbers get the column median, text gets the most common value."""

    def handle(self, df: pd.DataFrame) -> pd.DataFrame:
        filled = df.copy()
        numeric = filled.select_dtypes("number").columns
        text = filled.columns.difference(numeric)
        filled[numeric] = filled[numeric].fillna(filled[numeric].median())
        filled[text] = filled[text].fillna(filled[text].mode().iloc[0])
        return filled


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    return FillMissingValues().handle(DropMostlyEmptyColumns().handle(df))
