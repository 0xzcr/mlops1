import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


# define an abstract class for Data Ingestor
class DataIngestor(ABC):
    @abstractmethod
    def ingest(self, file_path: str) -> pd.DataFrame:
        """Abstract method to ingest data from a given file."""
        pass


# implement a concrete class for zip ingestion
class ZipDataIngestor(DataIngestor):
    def __init__(self, extract_dir: str = "extracted_data"):
        self.extract_dir = Path(extract_dir)

    def ingest(self, file_path: str) -> pd.DataFrame:
        """Extracts a .zip file and returns the one CSV inside it as a pandas DataFrame."""
        if not str(file_path).endswith(".zip"):
            raise ValueError("The provided file is not a .zip file.")

        with zipfile.ZipFile(file_path, "r") as zip_ref:
            zip_ref.extractall(self.extract_dir)

        csv_files = sorted(self.extract_dir.rglob("*.csv"))
        if len(csv_files) == 0:
            raise FileNotFoundError("No CSV file found in the extracted data.")
        if len(csv_files) > 1:
            raise ValueError("Multiple CSV files found. Please specify which one to use.")
        return pd.read_csv(csv_files[0])


# implement a concrete class for plain CSV files
class CsvDataIngestor(DataIngestor):
    def ingest(self, file_path: str) -> pd.DataFrame:
        return pd.read_csv(file_path)


# Implement a Factory to create DataIngestors
class DataIngestorFactory:
    @staticmethod
    def get_data_ingestor(file_extension: str) -> DataIngestor:
        """Returns the appropriate DataIngestor based on file extension."""
        if file_extension == ".zip":
            return ZipDataIngestor()
        if file_extension == ".csv":
            return CsvDataIngestor()
        raise ValueError(f"No ingestor available for file extension: {file_extension}")


def ingest(file_path: str) -> pd.DataFrame:
    return DataIngestorFactory.get_data_ingestor(Path(file_path).suffix).ingest(file_path)


if __name__ == "__main__":
    print(ingest("data/archive.zip").head())
