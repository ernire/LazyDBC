# LazyDBC

An exact distributed DBSCAN for HPC systems: MPI between nodes, and OpenMP or CUDA on each rank.

This README is work in progress.

## Test data

`data/aloi-8d.h5` holds the 8-dimensional RGB colour histograms of the ALOI images (110,250 points), adapted from
`aloi-8d.csv.gz` of the record below: the labels were removed and the values rounded to float32. The record is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

> E. Schubert, A. Zimek. *ELKI Multi-View Clustering Data Sets Based on the Amsterdam Library of Object Images
> (ALOI)*. Zenodo, 2010. https://doi.org/10.5281/zenodo.6355684

## License

MIT, see [LICENSE](LICENSE). The test data has its own license, above.
