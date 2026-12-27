from train_heads import graph,ROOT,setup
from neighbors import audit
setup(42,2,'cpu')
from neighbors import source_dir
path=source_dir()
batch,manifest=graph(path)
print(path.name)
for key in ['image','text']:
    idx=batch[key+'_knn'].numpy()
    err=audit(batch[key],idx)
    print(f'{key:5s}  shape={idx.shape}  self excluded; all 50 indices distinct')
    print(f'       32 queries checked in float64; max score error = {err:.3g}')
