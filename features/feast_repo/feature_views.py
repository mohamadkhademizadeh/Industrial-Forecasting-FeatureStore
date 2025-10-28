from feast import FeatureView, FileSource, Field
from feast.types import Float32
from datetime import timedelta

source = FileSource(path="../data/features/features.parquet", timestamp_field="ds")

throughput_view = FeatureView(
    name="throughput_feats",
    entities=["machine_id"],
    ttl=timedelta(days=30),
    schema=[
        Field(name="throughput", dtype=Float32),
        Field(name="throughput_lag1", dtype=Float32),
    ],
    online=False,
    source=source,
)
