Examples
========

Single-crystal one-side spectrum
--------------------------------

.. literalinclude:: ../examples/01_single_crystal_oneside.py
   :language: python

Crystal rotation
----------------

.. literalinclude:: ../examples/02_crystal_rotation.py
   :language: python

Powder spectrum
---------------

.. literalinclude:: ../examples/03_powder.py
   :language: python

Electric-field modulation
-------------------------

.. literalinclude:: ../examples/04_electric_field_modulation.py
   :language: python

Space-group expansion
---------------------

.. literalinclude:: ../examples/05_space_group_expansion.py
   :language: python

Parallel powder simulation
--------------------------

.. literalinclude:: ../examples/06_powder_parallel.py
   :language: python

Hyperfine splitting
-------------------

.. literalinclude:: ../examples/07_hyperfine.py
   :language: python

Energy-level diagram
--------------------

.. literalinclude:: ../examples/08_energy_levels.py
   :language: python

Parameter modulation
--------------------

.. literalinclude:: ../examples/09_param_modulation.py
   :language: python

High-order zero-field splitting
-------------------------------

.. literalinclude:: ../examples/10_high_order_zfs.py
   :language: python

Several spin centres
--------------------

.. literalinclude:: ../examples/11_multiple_spins.py
   :language: python

Crystal orientation
-------------------

.. literalinclude:: ../examples/12_crystal_orientation.py
   :language: python

Tensor orientation
------------------

.. literalinclude:: ../examples/13_tensor_orientation.py
   :language: python

Electric tensor orientation
---------------------------

.. literalinclude:: ../examples/14_etensor_orientation.py
   :language: python

Published cases
---------------
The scripts below are based on parameter sets and experimental conditions
reported in published work. They are grouped by their role in the paper.
Main-text cases are analysed in detail in the main text. Independent
validation cases start from the published spin Hamiltonian and extend the
analysis, most often by predicting the EFM spectrum; they therefore test the
code on systems studied by other groups rather than merely reproducing the
original figures.

Main-text cases
~~~~~~~~~~~~~~~

aCo with dg modulation
^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/aco_gmod.py
   :language: python

aCo with dA modulation
^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/aco_amod.py
   :language: python

TMCM-Mn with magnetic-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/tmcm_mn_mfm.py
   :language: python

TMCM-Mn with parameter modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/tmcm_mn_efm.py
   :language: python

Ce(III) powder with magnetic-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/ce_powder_mfm.py
   :language: python

Ce(III) powder with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/main_text_cases/ce_powder_efm.py
   :language: python

Independent validation
~~~~~~~~~~~~~~~~~~~~~~

Mn(Me6tren)Cl powder with magnetic-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/mn_me6tren_powder.py
   :language: python

Mn(Me6tren)Cl single crystal with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/mn_me6tren_sec.py
   :language: python

CaWO4:Ce with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/cawo4_ce_efm.py
   :language: python

CaWO4:Er with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/cawo4_er_efm.py
   :language: python

CaWO4:Nd with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/cawo4_nd_efm.py
   :language: python

CaWO4:Yb with electric-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/cawo4_yb_efm.py
   :language: python

ZnO:Mn with magnetic-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/zno_mn_mfm.py
   :language: python

ZnO:Mn with EFM prediction and SEC analysis
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/zno_mn_sec_analysis.py
   :language: python

HoW10 clock transitions with magnetic-field modulation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/how10_mfm.py
   :language: python

HoW10 EFM: one molecule versus two inversion-related molecules
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../examples/published/independent_validation/how10_efm.py
   :language: python

