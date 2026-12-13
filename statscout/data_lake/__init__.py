"""
Data Lake/Warehouse - Analytical storage with Parquet/Iceberg support.

Features:
- Parquet file format for columnar analytics
- Apache Iceberg table format (ACID, time travel, schema evolution)
- Partitioning and clustering
- Analytical query engine integration (DuckDB, Trino, Spark)
- Schema management and evolution
- Time travel and snapshot isolation
- Compaction and optimization
- Data lineage tracking
"""
from .warehouse import (
    DataLake,
    DataTable,
    TableSchema,
    ColumnSchema,
    TableMetadata,
    TableFormat,
    CompressionCodec,
    PartitionStrategy,
    WriteResult,
    QueryResult,
    DataLakeStorage,
    LocalFileStorage,
    QueryEngine,
    DuckDBEngine,
    create_table_schema,
    create_data_lake,
)

__all__ = [
    "DataLake",
    "DataTable",
    "TableSchema",
    "ColumnSchema",
    "TableMetadata",
    "TableFormat",
    "CompressionCodec",
    "PartitionStrategy",
    "WriteResult",
    "QueryResult",
    "DataLakeStorage",
    "LocalFileStorage",
    "QueryEngine",
    "DuckDBEngine",
    "create_table_schema",
    "create_data_lake",
]

__version__ = "1.0.0"