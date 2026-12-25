"""fill texels the bake rays missed (and the gaps between charts) with the nearest baked colour. usage: fill.py <builddir> <name>..."""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_erosion
D = sys.argv[1]
for n in sys.argv[2:]:
    N = np.asarray(Image.open(f'{D}/{n}_nrm.jpg').convert('RGB')).astype(int); ok = binary_erosion((N[:,:,2] > 110) & (np.abs(np.linalg.norm(N/127.5 - 1, axis=2) - 1) < .25), iterations=1)
    for k, q in (('col', 88), ('orm', 88), ('nrm', 88)):
        a = np.asarray(Image.open(f'{D}/{n}_{k}.jpg').convert('RGB')); s = ok.shape[0]//a.shape[0]; m = ok if s == 1 else ok.reshape(a.shape[0], s, -1, s).all((1, 3)); i = distance_transform_edt(~m, return_distances=False, return_indices=True)
        Image.fromarray(a[i[0], i[1]]).save(f'{D}/{n}_{k}.jpg', quality=q, subsampling=0 if k == 'nrm' else 2)
    print(n, 'covered', round(ok.mean(), 3))
