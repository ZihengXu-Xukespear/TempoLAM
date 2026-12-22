import json
from tempolam.models import TempoLAMCore
from tempolam.baselines import PoolingECE,GRUECE
if __name__=="__main__":
    print(json.dumps({c.__name__:c().parameter_counts() for c in (TempoLAMCore,PoolingECE,GRUECE)},indent=2))
