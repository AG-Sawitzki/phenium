# basic imports
import os

os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "20"
os.environ["RUST_BACKTRACE"] = "1"

from rich.traceback import install

install(show_locals=True)

# after preparing the anndata object:
import anndata as ad
import scanpy as sc
from phenium.io import save_anndata
from phenium.utils import run_leiden

# load the concatenated adata object
adata_cat = ad.read_h5ad('<path>')

# cluster the data using Leiden
adata_cat_leiden = run_leiden(adata_cat.copy(), resolution=0.175, gpu=True)

# rank the genes for celltyping
adata_cat_leiden_ranked = sc.tl.rank_genes_groups(
    adata_cat_leiden.copy(),
    groupby='leiden',
    copy=True
)

# save the object
save_anndata(
    adata_cat_leiden_ranked,
    prefix='cat_leiden_ranked',
    output_dir='<path>'
)

# initialize phenium object
import anndata as ad
import tifffile
from phenium.main import Phenium

xenium_dir = "<path>"
pheno_img = "<path>"
output_dir = "<path>"
config_path = "<path>"
prior_type = "<same as for the HPC processing>"
channels = ("DAPI", "CD44", "Vimentin") # same as for HPC processing
exclude = [
    "CD69",
    "CD206",
    "TCRgd",
    "CD16",
    "Osteopontin",
    "FoxP3",
    "CD11c",
    "CD36",
    "CD62L",
    "TCRab",
] # same as for HPC processing
cell_size = 8  # default value
seed = 37 # same as for HPC processing

ana = Phenium(
    SRT_dir=xenium_dir,
    IHC_path=pheno_img,
    output_dir=output_dir,
    config_path=config_path,
    prior_type=prior_type,
    channels=channels,
    exclude=exclude,
    cell_size=cell_size,
    seed=seed,
)

# check the IHC_overview and SRT_overview
# then choose the matching sections
ana.prepare(4, 12, quick=True, verbose=True)

# overwrite `ana.decon_dir` with the correct section from the HPC processing
ana.decon_dir = "<path>"

adata = ana.load_anndata(adata=ana.decon_dir / 'adata.h5ad')

ocis = []
for oci in adata.obs_names:
    if oci in adata_cat_leiden_ranked.obs_names:
        ocis.append(oci)

sub_adata = adata_cat_leiden_ranked[ocis]

ana.adata = sub_adata

# write two dictionaries
# one translates cluster to celltype
cluster_celltype_dict = {
    "0": "epithel",
    "1": "immune cell",
    "2": "epithel",
    "3": "endothel",
    "4": "epithel",
    "5": "epithel",
}

# the other asigns proteins to celltypes
# all proteins not assigned to any are automatically assigned to all celltypes
# if they should not be included at all, modify `exclude` (see above)
celltype_prot_dict = {
    "epithel": [
        "Epcam",
        "PanCK",
        "S100A9",
        "Caveolin",
        "CD31",
        "ITGB1",
    ],
    "immune cell": [
        "MHC II",
        "CD31",
        "CD45",
        "CD19",
        "CD20",
        "CD45R/B220",
        "CD68",
        "CD11b",
        "Iba1",
        "F4/80",
        "S100A9",
        "CD31",
        "ITGB1",
        "Ki67",
        "Ly6g",
        "CD3e",
        "CD8",
        "CD4",
    ],
    "endothel": ["CD31", "ITGB1"],
}

decon_img_IHC = ana.deconvolute(
    cluster_celltype_dict,
    celltype_prot_dict,
    verbose=True
)

tifffile.imwrite(
    ana.decon_dir / "decon_img_IHC.ome.tif",
    decon_img_IHC,
    bigtiff=True,
    metadata={
        "unit": "um",
        "axes": "ZCYX"
    },
    compression='lzma',
    compressionargs={'level': 20}
)
