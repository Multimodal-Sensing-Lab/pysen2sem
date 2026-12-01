"""Report actual Git tree changes between the two recorded revisions."""
from pathlib import Path
import argparse,subprocess
B=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('repository',type=Path);a=p.parse_args()
def git(*args):return subprocess.check_output(['git','-C',str(a.repository),*args],text=True)
old=git('rev-parse','0ba99f8').strip();new=git('rev-parse','3760ec7552bc6bb3970053cc5101060161ad46fd').strip();diff=git('diff','--name-status',old,new);report=old+'\n'+new+'\n'+diff;(B/'git_tree_difference.txt').write_text(report);print(report)
