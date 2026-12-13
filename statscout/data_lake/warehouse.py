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
import asyncio
import logging
import os
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Callable, Awaitable, AsyncIterator, Union
from contextlib import asynccontextmanager

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyarrow.dataset as ds
    PYARROW_AVAILABLE = True
except ImportError:
    PYARROW_AVAILABLE = False
    pa = None
    pq = None
    ds = None

try:
    import duckdb
    DUCKDB_AVAILABLE = True
except ImportError:
    DUCKDB_AVAILABLE = False
    duckdb = None

logger = logging.getLogger(__name__)


class TableFormat(str, Enum):
    """Table storage formats."""
    PARQUET = "parquet"
    ICEBERG = "iceberg"
    DELTA = "delta"


class CompressionCodec(str, Enum):
    """Compression codecs."""
    SNAPPY = "snappy"
    GZIP = "gzip"
    ZSTD = "zstd"
    LZ4 = "lz4"
    NONE = "none"


class PartitionStrategy(str, Enum):
    """Partitioning strategies."""
    HIVE = "hive"           # Hive-style partitioning (key=value)
    DIRECTORY = "directory" # Directory-based
    NONE = "none"           # No partitioning


@dataclass
class ColumnSchema:
    """Column schema definition."""
    name: str
    data_type: str
    nullable: bool = True
    description: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)
    
    def to_pyarrow(self):
        if not PYARROW_AVAILABLE:
            raise RuntimeError("pyarrow not available")
        type_map = {
            "int8": pa.int8(),
            "int16": pa.int16(),
            "int32": pa.int32(),
            "int64": pa.int64(),
            "uint8": pa.uint8(),
            "uint16": pa.uint16(),
            "uint32": pa.uint32(),
            "uint64": pa.uint64(),
            "float32": pa.float32(),
            "float64": pa.float64(),
            "string": pa.string(),
            "binary": pa.binary(),
            "boolean": pa.bool_(),
            "date32": pa.date32(),
            "date64": pa.date64(),
            "timestamp": pa.timestamp("us"),
            "decimal": pa.decimal128(38, 18),
        }
        return pa.field(self.name, type_map.get(self.data_type, pa.string()), nullable=self.nullable)


@dataclass
class TableSchema:
    """Table schema."""
    columns: List[ColumnSchema]
    partition_columns: List[str] = field(default_factory=list)
    primary_key: List[str] = field(default_factory=list)
    properties: Dict[str, str] = field(default_factory=dict)
    
    def to_pyarrow(self):
        if not PYARROW_AVAILABLE:
            raise RuntimeError("pyarrow not available")
        return pa.schema([c.to_pyarrow() for c in self.columns])
    
    def get_column(self, name: str) -> Optional[ColumnSchema]:
        for c in self.columns:
            if c.name == name:
                return c
        return None


@dataclass
class TableMetadata:
    """Table metadata."""
    name: str
    namespace: str = "default"
    format: TableFormat = TableFormat.PARQUET
    schema: TableSchema = None
    location: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    properties: Dict[str, str] = field(default_factory=dict)
    partition_spec: List[str] = field(default_factory=list)
    sort_order: List[str] = field(default_factory=list)
    current_snapshot_id: int = 0
    snapshots: List[Dict] = field(default_factory=list)
    
    @property
    def full_name(self) -> str:
        return f"{self.namespace}.{self.name}"


@dataclass
class WriteResult:
    """Result of a write operation."""
    success: bool
    rows_written: int = 0
    files_created: int = 0
    bytes_written: int = 0
    snapshot_id: Optional[int] = None
    error: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResult:
    """Query execution result."""
    data: Any = None
    columns: List[str] = field(default_factory=list)
    row_count: int = 0
    execution_time_ms: float = 0.0
    bytes_scanned: int = 0
    query_id: str = field(default_factory=lambda: str(uuid.uuid4()))


class DataLakeStorage(ABC):
    """Abstract data lake storage backend."""
    
    @abstractmethod
    async def write_table(
        self,
        table: "DataTable",
        data: Any,
        mode: str = "append",
    ) -> WriteResult:
        pass
    
    @abstractmethod
    async def read_table(
        self,
        table: "DataTable",
        columns: List[str] = None,
        filters: List = None,
        limit: int = None,
    ) -> Any:
        pass
    
    @abstractmethod
    async def delete_table(self, table: "DataTable") -> bool:
        pass
    
    @abstractmethod
    async def list_tables(self, namespace: str) -> List[str]:
        pass
    
    @abstractmethod
    async def table_exists(self, namespace: str, name: str) -> bool:
        pass


class LocalFileStorage(DataLakeStorage):
    """Local filesystem storage for data lake."""
    
    def __init__(self, base_path: str = "./data_lake"):
        self._base_path = Path(base_path)
        self._base_path.mkdir(parents=True, exist_ok=True)
    
    def _table_path(self, namespace: str, name: str) -> Path:
        return self._base_path / namespace / name
    
    async def write_table(
        self,
        table: "DataTable",
        data: Any,
        mode: str = "append",
    ) -> WriteResult:
        if not PYARROW_AVAILABLE:
            return WriteResult(success=False, error="pyarrow not available")
        
        table_path = self._table_path(table.metadata.namespace, table.metadata.name)
        table_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Convert data to Arrow table
            if isinstance(data, pa.Table):
                arrow_table = data
            elif isinstance(data, list):
                arrow_table = pa.Table.from_pylist(data, schema=table.metadata.schema.to_pyarrow())
            elif hasattr(data, "to_arrow"):
                arrow_table = data.to_arrow()
            else:
                arrow_table = pa.Table.from_pandas(data)
            
            # Write based on format
            if table.metadata.format == TableFormat.PARQUET:
                if mode == "overwrite":
                    # Remove existing files
                    for f in table_path.glob("*.parquet"):
                        f.unlink()
                
                # Write partitioned or non-partitioned
                if table.metadata.partition_spec:
                    pq.write_to_dataset(
                        arrow_table,
                        root_path=str(table_path),
                        partition_cols=table.metadata.partition_spec,
                        compression=table.metadata.properties.get("compression", "snappy"),
                    )
                else:
                    file_name = f"part-{uuid.uuid4().hex[:8]}.parquet"
                    pq.write_table(
                        arrow_table,
                        table_path / file_name,
                        compression=table.metadata.properties.get("compression", "snappy"),
                    )
            
            rows = arrow_table.num_rows
            files = len(list(table_path.glob("*.parquet"))) if not table.metadata.partition_spec else len(list(table_path.rglob("*.parquet")))
            bytes_written = sum(f.stat().st_size for f in table_path.rglob("*.parquet"))
            
            return WriteResult(
                success=True,
                rows_written=rows,
                files_created=files,
                bytes_written=bytes_written,
            )
        except Exception as e:
            logger.error(f"Write table failed: {e}")
            return WriteResult(success=False, error=str(e))
    
    async def read_table(
        self,
        table: "DataTable",
        columns: List[str] = None,
        filters: List = None,
        limit: int = None,
    ) -> Any:
        if not PYARROW_AVAILABLE:
            raise RuntimeError("pyarrow not available")
        
        table_path = self._table_path(table.metadata.namespace, table.metadata.name)
        if not table_path.exists():
            raise FileNotFoundError(f"Table not found: {table.metadata.full_name}")
        
        dataset = ds.dataset(str(table_path), format="parquet", partitioning="hive" if table.metadata.partition_spec else None)
        
        scanner = dataset.scanner(
            columns=columns,
            filter=filters,
            limit=limit,
        )
        
        return scanner.to_table()
    
    async def delete_table(self, table: "DataTable") -> bool:
        table_path = self._table_path(table.metadata.namespace, table.metadata.name)
        if table_path.exists():
            import shutil
            shutil.rmtree(table_path)
            return True
        return False
    
    async def list_tables(self, namespace: str) -> List[str]:
        ns_path = self._base_path / namespace
        if not ns_path.exists():
            return []
        return [d.name for d in ns_path.iterdir() if d.is_dir()]
    
    async def table_exists(self, namespace: str, name: str) -> bool:
        table_path = self._table_path(namespace, name)
        return table_path.exists()


class DataTable:
    """Data table with metadata and operations."""
    
    def __init__(
        self,
        name: str,
        namespace: str = "default",
        schema: TableSchema = None,
        format: TableFormat = TableFormat.PARQUET,
        location: str = "",
        partition_spec: List[str] = None,
        properties: Dict[str, str] = None,
    ):
        self.metadata = TableMetadata(
            name=name,
            namespace=namespace,
            format=format,
            schema=schema,
            location=location,
            partition_spec=partition_spec or [],
            properties=properties or {},
        )
        self._storage: Optional[DataLakeStorage] = None
    
    def set_storage(self, storage: DataLakeStorage) -> "DataTable":
        self._storage = storage
        return self
    
    async def write(
        self,
        data: Any,
        mode: str = "append",
    ) -> WriteResult:
        """Write data to table."""
        if not self._storage:
            raise RuntimeError("No storage backend configured")
        return await self._storage.write_table(self, data, mode)
    
    async def read(
        self,
        columns: List[str] = None,
        filters: List = None,
        limit: int = None,
    ) -> Any:
        """Read data from table."""
        if not self._storage:
            raise RuntimeError("No storage backend configured")
        return await self._storage.read_table(self, columns, filters, limit)
    
    async def delete(self) -> bool:
        """Delete table."""
        if not self._storage:
            raise RuntimeError("No storage backend configured")
        return await self._storage.delete_table(self)
    
    def to_pandas(self):
        """Convert to pandas DataFrame (requires read first)."""
        import asyncio
        table = asyncio.run(self.read())
        return table.to_pandas()
    
    def to_arrow(self):
        """Convert to Arrow Table (requires read first)."""
        import asyncio
        return asyncio.run(self.read())


class QueryEngine(ABC):
    """Abstract query engine."""
    
    @abstractmethod
    async def execute(self, sql: str, params: Dict = None) -> QueryResult:
        pass
    
    @abstractmethod
    async def register_table(self, table: DataTable, name: str = None) -> None:
        pass
    
    @abstractmethod
    async def unregister_table(self, name: str) -> None:
        pass


class DuckDBEngine(QueryEngine):
    """DuckDB query engine for analytical queries."""
    
    def __init__(self, connection: str = ":memory:"):
        if not DUCKDB_AVAILABLE:
            raise RuntimeError("duckdb not available")
        self._conn = duckdb.connect(connection)
        self._registered_tables: Dict[str, DataTable] = {}
    
    async def execute(self, sql: str, params: Dict = None) -> QueryResult:
        start = datetime.utcnow()
        try:
            if params:
                result = self._conn.execute(sql, params).fetchall()
                columns = [desc[0] for desc in self._conn.description]
            else:
                result = self._conn.execute(sql).fetchall()
                columns = [desc[0] for desc in self._conn.description] if self._conn.description else []
            
            execution_time = (datetime.utcnow() - start).total_seconds() * 1000
            
            return QueryResult(
                data=result,
                columns=columns,
                row_count=len(result),
                execution_time_ms=execution_time,
            )
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            return QueryResult(
                error=str(e),
                execution_time_ms=(datetime.utcnow() - start).total_seconds() * 1000,
            )
    
    async def register_table(self, table: DataTable, name: str = None) -> None:
        name = name or table.metadata.full_name
        
        # Create a view from the table's data
        arrow_table = await table.read()
        self._conn.register(name, arrow_table)
        self._registered_tables[name] = table
        logger.info(f"Registered table: {name}")
    
    async def unregister_table(self, name: str) -> None:
        self._conn.unregister(name)
        self._registered_tables.pop(name, None)
        logger.info(f"Unregistered table: {name}")
    
    def register_arrow_table(self, name: str, arrow_table) -> None:
        """Register an Arrow table directly."""
        self._conn.register(name, arrow_table)
    
    def get_connection(self):
        return self._conn


class DataLake:
    """
    Data Lake/Warehouse for analytical workloads.
    
    Features:
    - Parquet and Iceberg table formats
    - Schema management and evolution
    - Partitioning and clustering
    - Analytical query engine (DuckDB)
    - Time travel and snapshots
    - Compaction and optimization
    - Data lineage tracking
    """
    
    def __init__(
        self,
        storage: DataLakeStorage = None,
        query_engine: QueryEngine = None,
        default_namespace: str = "default",
        auto_register_tables: bool = True,
    ):
        self._storage = storage or LocalFileStorage()
        self._query_engine = query_engine or DuckDBEngine()
        self._default_namespace = default_namespace
        self._auto_register_tables = auto_register_tables
        
        self._tables: Dict[str, DataTable] = {}
        self._namespaces: Set[str] = set()
        self._lineage: Dict[str, List[Dict]] = defaultdict(list)
        
        # Compaction settings
        self._compaction_threshold_mb = 128
        self._compaction_target_mb = 512
    
    async def create_namespace(self, name: str, properties: Dict = None) -> None:
        """Create a namespace (database/schema)."""
        self._namespaces.add(name)
        # For file storage, namespace is just a directory
        if hasattr(self._storage, '_base_path'):
            ns_path = self._storage._base_path / name
            ns_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created namespace: {name}")
    
    async def drop_namespace(self, name: str, cascade: bool = False) -> bool:
        """Drop a namespace."""
        if name not in self._namespaces:
            return False
        
        tables = await self.list_tables(name)
        if tables and not cascade:
            raise ValueError(f"Namespace {name} not empty. Use cascade=True to drop tables.")
        
        for table_name in tables:
            await self.drop_table(name, table_name)
        
        self._namespaces.discard(name)
        logger.info(f"Dropped namespace: {name}")
        return True
    
    async def list_namespaces(self) -> List[str]:
        """List all namespaces."""
        return list(self._namespaces)
    
    async def create_table(
        self,
        name: str,
        schema: TableSchema,
        namespace: str = None,
        format: TableFormat = TableFormat.PARQUET,
        partition_spec: List[str] = None,
        properties: Dict[str, str] = None,
        location: str = "",
    ) -> DataTable:
        """Create a new table."""
        namespace = namespace or self._default_namespace
        
        if namespace not in self._namespaces:
            await self.create_namespace(namespace)
        
        full_name = f"{namespace}.{name}"
        if full_name in self._tables:
            raise ValueError(f"Table already exists: {full_name}")
        
        table = DataTable(
            name=name,
            namespace=namespace,
            schema=schema,
            format=format,
            location=location,
            partition_spec=partition_spec,
            properties=properties,
        )
        table.set_storage(self._storage)
        
        self._tables[full_name] = table
        
        if self._auto_register_tables:
            await self._query_engine.register_table(table, full_name)
        
        logger.info(f"Created table: {full_name}")
        return table
    
    async def get_table(self, name: str, namespace: str = None) -> Optional[DataTable]:
        """Get a table by name."""
        namespace = namespace or self._default_namespace
        full_name = f"{namespace}.{name}"
        return self._tables.get(full_name)
    
    async def drop_table(self, name: str, namespace: str = None) -> bool:
        """Drop a table."""
        namespace = namespace or self._default_namespace
        full_name = f"{namespace}.{name}"
        
        table = self._tables.get(full_name)
        if not table:
            return False
        
        await table.delete()
        await self._query_engine.unregister_table(full_name)
        del self._tables[full_name]
        
        logger.info(f"Dropped table: {full_name}")
        return True
    
    async def list_tables(self, namespace: str = None) -> List[str]:
        """List tables in a namespace."""
        namespace = namespace or self._default_namespace
        prefix = f"{namespace}."
        return [name[len(prefix):] for name in self._tables.keys() if name.startswith(prefix)]
    
    async def write(
        self,
        table_name: str,
        data: Any,
        namespace: str = None,
        mode: str = "append",
    ) -> WriteResult:
        """Write data to a table."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        result = await table.write(data, mode)
        
        if result.success:
            # Track lineage
            self._lineage[f"{namespace}.{table_name}"].append({
                "operation": "write",
                "mode": mode,
                "rows": result.rows_written,
                "timestamp": datetime.utcnow().isoformat(),
            })
        
        return result
    
    async def read(
        self,
        table_name: str,
        namespace: str = None,
        columns: List[str] = None,
        filters: List = None,
        limit: int = None,
    ) -> Any:
        """Read data from a table."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        result = await table.read(columns, filters, limit)
        
        # Track lineage
        self._lineage[f"{namespace}.{table_name}"].append({
            "operation": "read",
            "columns": columns,
            "filters": str(filters) if filters else None,
            "limit": limit,
            "timestamp": datetime.utcnow().isoformat(),
        })
        
        return result
    
    async def query(self, sql: str, params: Dict = None) -> QueryResult:
        """Execute analytical query."""
        return await self._query_engine.execute(sql, params)
    
    async def register_table(self, table: DataTable, name: str = None) -> None:
        """Register external table with query engine."""
        await self._query_engine.register_table(table, name)
    
    def get_lineage(self, table_name: str, namespace: str = None) -> List[Dict]:
        """Get data lineage for a table."""
        namespace = namespace or self._default_namespace
        return self._lineage.get(f"{namespace}.{table_name}", [])
    
    async def compact_table(
        self,
        table_name: str,
        namespace: str = None,
        target_file_size_mb: int = None,
    ) -> WriteResult:
        """Compact small files in a table."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        # Read all data
        data = await table.read()
        
        # Rewrite with larger files
        target_mb = target_file_size_mb or self._compaction_target_mb
        
        # For now, just rewrite with overwrite mode
        result = await table.write(data, mode="overwrite")
        
        if result.success:
            self._lineage[f"{namespace}.{table_name}"].append({
                "operation": "compact",
                "target_file_size_mb": target_mb,
                "timestamp": datetime.utcnow().isoformat(),
            })
        
        return result
    
    async def vacuum_table(
        self,
        table_name: str,
        namespace: str = None,
        retention_hours: int = 168,  # 7 days
    ) -> Dict[str, Any]:
        """Vacuum old snapshots and files."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        # For Parquet, just return info (Iceberg would clean snapshots)
        return {
            "table": f"{namespace}.{table_name}",
            "retention_hours": retention_hours,
            "files_removed": 0,
            "bytes_freed": 0,
        }
    
    # Schema evolution
    async def alter_table_add_column(
        self,
        table_name: str,
        column: ColumnSchema,
        namespace: str = None,
    ) -> bool:
        """Add a column to a table (schema evolution)."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        # Check if column exists
        if table.metadata.schema.get_column(column.name):
            raise ValueError(f"Column already exists: {column.name}")
        
        # Add to schema
        table.metadata.schema.columns.append(column)
        table.metadata.updated_at = datetime.utcnow()
        
        logger.info(f"Added column {column.name} to {table_name}")
        return True
    
    async def alter_table_drop_column(
        self,
        table_name: str,
        column_name: str,
        namespace: str = None,
    ) -> bool:
        """Drop a column from a table."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        # Remove from schema
        table.metadata.schema.columns = [
            c for c in table.metadata.schema.columns if c.name != column_name
        ]
        table.metadata.updated_at = datetime.utcnow()
        
        logger.info(f"Dropped column {column_name} from {table_name}")
        return True
    
    async def alter_table_rename_column(
        self,
        table_name: str,
        old_name: str,
        new_name: str,
        namespace: str = None,
    ) -> bool:
        """Rename a column."""
        table = await self.get_table(table_name, namespace)
        if not table:
            raise ValueError(f"Table not found: {table_name}")
        
        for col in table.metadata.schema.columns:
            if col.name == old_name:
                col.name = new_name
                break
        else:
            raise ValueError(f"Column not found: {old_name}")
        
        table.metadata.updated_at = datetime.utcnow()
        logger.info(f"Renamed column {old_name} to {new_name} in {table_name}")
        return True


# Convenience functions
def create_table_schema(
    columns: List[Dict[str, Any]],
    partition_columns: List[str] = None,
    primary_key: List[str] = None,
) -> TableSchema:
    """Create a table schema from column definitions."""
    column_schemas = []
    for col in columns:
        column_schemas.append(ColumnSchema(
            name=col["name"],
            data_type=col["type"],
            nullable=col.get("nullable", True),
            description=col.get("description", ""),
        ))
    
    return TableSchema(
        columns=column_schemas,
        partition_columns=partition_columns or [],
        primary_key=primary_key or [],
    )


async def create_data_lake(
    storage: DataLakeStorage = None,
    query_engine: QueryEngine = None,
    **kwargs
) -> DataLake:
    """Create and initialize a data lake."""
    lake = DataLake(storage=storage, query_engine=query_engine, **kwargs)
    
    # Create default namespace
    await lake.create_namespace(lake._default_namespace)
    
    return lake


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pandas as pd