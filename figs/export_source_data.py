"""Source data of the figures under their numbers in the paper. The tables are written when a panel is drawn
(style.dump_source, one CSV per panel in figs/source_data); this collects them in ../nature_package/source_data,
one folder and one workbook per figure, images as CSV. Run after the figures are redrawn."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import make_nature_package as M
os.makedirs(M.PKG, exist_ok=True); M.build_source()
if os.path.exists(os.path.join(M.PKG, '.results_stats.json')): M.build_index()          # README counts and MANIFEST follow the new tables
