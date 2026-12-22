# Write the synthetic example project (config.toml, data/input1.csv, data/ids.csv, data/network/)
kinopt example my-project
cd my-project

# Check the inputs, then fit (64 starts by default; the example's config.toml uses 4)
kinopt validate --config config.toml
kinopt run --config config.toml

# The same fit with kinopt-local (its options use underscores, as in earlier versions)
kinopt-local --config config.toml

# Every run writes a run bundle; check it against the contract and its hashes
kinopt bundle --check results/results.kinopt.zip

# Network readout tables and curve similarity as CSV
kinopt readout results --out results/readout
kinopt similarity results --out results/curve_similarity.csv
