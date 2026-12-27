"""Fig. 3 of the paper: the ocean panels a-f of fig_ocean.py without the tracer panels g-j.
Run fig_ocean.py first: it exports the panels."""
from brick import Brick
B = Brick('fig_ocean6'); B.row([('a', 'oc_a_map'), ('b', 'oc_b_lead'), ('c', 'oc_c_years')], gutter=3.6, gap=3.0); B.row([('d', 'oc_d_maps'), ('e', 'oc_e_drifter'), ('f', 'oc_f_eddy')], gutter=3.6); B.render()
