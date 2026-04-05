---
name: unconstrain-spacegroup-parameter
description: Unconstarin a parameter constrained by the spacegroup symmertry in the diffpy.srfit code performing the PDF(Pair Distribution Function) analysis. Activate when user specifically asks to unconstrain spacegroup parameters
---

Currently supported parameters: a, b, c, alpha, beta, gamma, atom.x, atom.y, atom.z. 

If a parameter is not supported here:
1. Verify if it is a spacegroup parameter(lattice parameters, atoms positions, and atomicc displacement parameters).
2. Give instructions about how to unconstrain them.

If a parameter is supported:
1. Complete the script as usual
2. Add the following changes after ``constrainAsSpaceGroup`` is called:
   1. Constrain the Parameterset to which the parameter is belonged constrain all the parameters.
   2. Let the Parameterset to unconstrain the specific parameter.
   
You can 
1. constrain the lattice parameter set by `sgpars._constrainLattice()`
2. constrain the xyz parameter set by `sgpars._constrainXYZs()`
suppose `sgpars` is the object returned by `constrainAsSpacegroup`
   
a, b, c parameter is created as `pdfgenerator.phase.lattice.<parameter-name>` and belongs to the parameterset `pdfgenerator.phase.lattice`
xyz parametetr is created as `pdfgenerator.phase.getScatters()[<atom-index>].<parameter-name>` and belongs to the parameterset `pdfgenerator.phase.getScatters()`

