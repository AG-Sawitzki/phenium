# phenium
Deconvolution of Immunohistochemistry

> [!IMPORTANT]
> A Linux-64 system is currently strictly necessary!
> A cuda 12.9 compatible GPU is required!

### ProSeg
Install ProSeg by running the command below in the phenium directory.
```
pixi run cargo install --version 3.2.0 proseg
```

## running on multiple slides
Often tissue-punches are spread over multiple TMAs, processing then becomes a task best suited for a HPC-Cluster.\
If the pipeline has to be run on each tissue-type separately either mark the sections with the Xenium interface before starting the run, or prepare the folders manually after recording.\
Then write a short script that submits jobs to the HPC &#150; see `phenium.io.submit_sbatch()` for an example function for writing job-files &#150; which execute the `hpc_phenium.py` script. The `hpc_phenium.py` script take only the most basic arguments, and cannot perform image registration, thus no deconvolution. The script is simply used to run ProSeg and construct the anndata-object for each section identified in the Xenium-Morpholgy-Image.\ 
The custom script iterates through the Xenium- or manually-prepared folders, reads the morphology-focus image, transcripts parquet, and, if the Xenium-Onboard-Analysis is passed as prior-argument, the nucleus boundaries parquet file, too.\
After preparing the anndata objects the script should also concatenate them. This object can then be used to cluster and identify the celltypes present in the tissues.\
When running the deconvolution for a specific section, include the concatenate anndata-object as source for the cluster number, or celltype, if already determined.

