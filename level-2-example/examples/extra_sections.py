# --- combine profile and two parameter set as one contribution---
contribution = FitContribution("pdfcontribution")
contribution.setProfile(profile)
contribution.addProfileGenerator(pdfgenerator1)
contribution.addProfileGenerator(pdfgenerator2)
contribution.setEquation("s0*(s1*G1 + (1-s1)*G2)")

# --- create optimization recipe with two structural parameter set ---
recipe = FitRecipe()
recipe.addContribution(contribution)
recipe.addVar(contribution.s0, name="s0", fixed=False)
recipe.addVar(contribution.s1, name="s1", fixed=False)
recipe.restrain("s0", lb=0.0, scaled=True)
recipe.restrain("s1", lb=0.0, ub=1.0, scaled=True)
for pdfgenerator, space_group in zip(
    [pdfgenerator1, pdfgenerator2], [spacegroup1, spacegroup2]
):
    pdfgenerator.qdamp.value = QDAMP
    pdfgenerator.qbroad.value = QBROAD
    pdfgenerator.setQmax(QMAX)
    pdfgenerator.setQmin(QMIN)
    structure_parset = pdfgenerator.phase
    spacegroupparams = constrainAsSpaceGroup(structure_parset, space_group)
    for par in spacegroupparams.latpars:
        recipe.addVar(par, name=par.name, fixed=False)
    for par in spacegroupparams.xyzpars:
        recipe.addVar(par, name=par.name, fixed=False)
    for par in spacegroupparams.adppars:
        recipe.addVar(par, name=par.name, fixed=False)

    recipe.addVar(pdfgenerator.delta1)
    recipe.addVar(contribution.delta2)

# --- combine profile and structural parameter set in one contribution with finite crystallite size damping ---
import warnings

from diffpy.srfit.pdf.characteristicfunctions import sphericalCF
import numpy

contribution.registerFunction(sphericalCF, name="f")
contribution.setEquation("s1*G1*f")

# --- create optimization recipe with finite crystallite size damping ---
recipe = FitRecipe()
recipe.addContribution(contribution)
recipe.addVar(contribution.s1, name="s1", fixed=False)
recipe.addVar(contribution.psize, name="psize", fixed=False)
pdfgenerator.qdamp.value = QDAMP
pdfgenerator.qbroad.value = QBROAD
pdfgenerator.setQmax(QMAX)
pdfgenerator.setQmin(QMIN)
structure_parset = pdfgenerator.phase
spacegroupparams = constrainAsSpaceGroup(structure_parset, space_group)
for par in spacegroupparams.latpars:
    recipe.addVar(par, name=par.name, fixed=False)
for par in spacegroupparams.xyzpars:
    recipe.addVar(par, name=par.name, fixed=False)
for par in spacegroupparams.adppars:
    recipe.addVar(par, name=par.name, fixed=False)

recipe.addVar(pdfgenerator.delta1)
recipe.addVar(contribution.delta2)

# --- create structural parameter set with substituted atoms ---
from diffpy.structure.atom import Atom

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
for atom in structure:
    if "atom_to_be_substituted" in atom.element:
        structure.addNewAtom(Atom("atom_to_substitute", xyz=atom.xyz))
sg = getattr(stru_parser, "spacegroup", None)
spacegroup = sg.short_name if sg is not None else "P1"
pdfgenerator = PDFGenerator(f"G1")
pdfgenerator.setStructure(structure)
if run_parallel:
    pdfgenerator.parallel(ncpu=ncpu, mapfunc=pool.map)


# --- create optimization recipe with substituted atoms ---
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
recipe.newVar(name="<new_atom>_occupancy", value=new_atom_occupancy)
for atom in recipe.pdfcontribution.pdfgenerator.phase.atoms:
    if atom.element == "atom_to_be_substituted":
        recipe.constrain(atom.occupancy, "1.0 - <new_atom>_occupancy")
    elif atom.element == "atom_to_substitute":
        recipe.constrain(atom.occupancy, "<new_atom>_occupancy")
recipe.fix("all")
