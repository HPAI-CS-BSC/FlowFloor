"""
cpupc_legalizer — optional post-processing for FlowFloor_legalize.py
====================================================================

``floorset_legalizer.py`` is the floorset convex legalizer (CasADi / IPOPT)
written by the authors of CPUPC (https://github.com/jordicf/CPUPC); it is not
part of the public CPUPC repository and is included with credit to them (see
NOTICE). ``floorset_io.py`` converts
FloorSet-Lite candidates to its FPEF input format and back.

Needs the extra dependencies in requirements-legalizer.txt. Nothing else in the
repository imports this package, so inference and training run without CasADi.
"""
