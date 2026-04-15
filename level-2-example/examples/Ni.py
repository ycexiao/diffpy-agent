"""
Simplest PDF refinement example.
"""

from diffpy.structure.parsers import getParser
from pathlib import Path
from diffpy.srfit.pdf import PDFGenerator
import numpy
import warnings
from diffpy.srfit.fitbase import Profile
from diffpy.srfit.pdf import PDFParser
from pathlib import Path
from diffpy.srfit.fitbase import FitContribution
from diffpy.srfit.fitbase import FitRecipe
from diffpy.srfit.structure import constrainAsSpaceGroup
import warnings

# --- load user inputs ---
# meta: simple
profile_path = Path("data/Ni.gr").resolve()
structure_path = Path("data/Ni.cif").resolve()
equation_string = "s0*G1"
qmax = None
qmin = None
xmin = None
xmax = None
dx = None
run_parallel = True

# --- create experiment data profile ---
profile = Profile()
parser = PDFParser()
parser.parseString(Path(profile_path).read_text())
profile.loadParsedData(parser)
if qmin:
    profile.meta["qmin"] = qmin
if qmax:
    profile.meta["qmax"] = qmax
profile.setCalculationRange(xmin=xmin, xmax=xmax, dx=dx)

# --- create structural parameter set ---
# meta: cif;run_parallel
if run_parallel:
    try:
        import multiprocessing
        from multiprocessing import Pool

        import psutil

        syst_cores = multiprocessing.cpu_count()
        cpu_percent = psutil.cpu_percent()
        avail_cores = numpy.floor((100 - cpu_percent) / (100.0 / syst_cores))
        ncpu = int(numpy.max([1, avail_cores]))
        pool = Pool(processes=ncpu)
    except ImportError:
        warnings.warn(
            "\nYou don't appear to have the necessary packages for "
            "parallelization. Proceeding without parallelization."
        )
        run_parallel = False
stru_parser = getParser("cif")
structure = stru_parser.parse(structure_path.read_text())
sg = getattr(stru_parser, "spacegroup", None)
spacegroup = sg.short_name if sg is not None else "P1"
pdfgenerator = PDFGenerator(f"G1")
pdfgenerator.setStructure(structure)
if run_parallel:
    pdfgenerator.parallel(ncpu=ncpu, mapfunc=pool.map)


# --- combine profile and parameter set as one contribution ---
contribution = FitContribution("pdfcontribution")
contribution.setProfile(profile)
contribution.addProfileGenerator(pdfgenerator)
contribution.setEquation(equation_string)

# --- create optimization recipe ---
recipe = FitRecipe()
recipe.addContribution(contribution)
delta1 = getattr(pdfgenerator, "delta1")
delta2 = getattr(pdfgenerator, "delta2")
s0 = getattr(contribution, "s0")
qdamp = getattr(pdfgenerator, "qdamp")
qbroad = getattr(pdfgenerator, "qbroad")
recipe.addVar(delta1, name="delta1", fixed=False)
recipe.addVar(delta2, name="delta2", fixed=False)
recipe.addVar(s0, name="s0", fixed=False)
recipe.addVar(qdamp, name="qdamp", fixed=False)
recipe.addVar(qbroad, name="qbroad", fixed=False)
structure_parset = pdfgenerator.phase
spacegroupparams = constrainAsSpaceGroup(structure_parset, spacegroup)
for par in spacegroupparams.latpars:
    recipe.addVar(par, name=par.name, fixed=False)
for par in spacegroupparams.xyzpars:
    recipe.addVar(par, name=par.name, fixed=False)
for par in spacegroupparams.adppars:
    recipe.addVar(par, name=par.name, fixed=False)
recipe.fix("all")
