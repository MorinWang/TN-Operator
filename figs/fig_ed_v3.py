"""Extended Data Figs 5, 6 and 10 of the paper, assembled from panels of fig1.py, fig3.py, fig4p.py and fig_knd.py.
ED5: four-dimensional phase space in a tensor train (slices on top of the panels of fig4p.py).
ED6: six-dimensional phase space in a tensor train (slices and Landau damping on top of the panels of fig_knd.py).
ED10: moving a dye as a tensor train (the step of fig1.py, bonds, memory and reads, and the front, memory, time and zoom panels of fig3.py)."""
from brick import Brick
B = Brick('fig_ed5'); B.row([('a', 'f4p_a_slices')], gap=3.0); B.row([('b', 'f4p_b_energy'), ('c', 'f4p_c_error'), ('d', 'f4p_d_need'), ('e', 'f4p_e_bond')], gutter=3.4, gap=3.0)
B.row([('f', 'f4p_f_storage'), ('g', 'f4p_g_memory'), ('h', 'f4p_h_time')], gutter=3.4); B.render()
B = Brick('fig_ed6'); B.row([('a', 'knd_a_landau'), ('b', 'knd_b_twostream')], gutter=3.6, gap=3.0); B.row([('c', 'knd_d_twostream'), ('d', 'knd_e_rate'), ('e', 'knd_f_need')], gutter=3.4, gap=3.0)
B.row([('f', 'knd_g_bond'), ('g', 'knd_h_storage'), ('h', 'knd_i_time'), ('i', 'knd_j_resol')], gutter=3.4); B.render()
B = Brick('fig_ed10'); B.row([('a', 'f1_c_step')], gap=3.0); B.row([('b', 'f3_b_fields'), ('c', 'hold_e_control')], gutter=3.6, gap=3.0)
B.row([('d', 'f1_e_bonds'), ('e', 'f1_f_memory'), ('f', 'f1_g_reads'), ('g', 'f3_e_selfconv')], gutter=3.4, gap=3.0)
B.row([('h', 'f3_f_memory'), ('i', 'hold_x_var'), ('j', 'hold_y_ratio'), ('k', 'f3_d_front')], gutter=3.4, gap=3.0); B.row([('l', 'f3_h_zoom')]); B.render()
