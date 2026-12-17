"""Package both inference modules and verify the three-input CLI outside the project."""
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
root=Path(__file__).resolve().parent
dst=root/'models_kfunc'
manifest=json.loads((dst/'manifest.json').read_text())
with ZipFile(root/'k4_inference.zip','w',ZIP_DEFLATED) as bundle:
    for file,digest in manifest['sha256'].items():
        assert hashlib.sha256((dst/file).read_bytes()).hexdigest()==digest
        bundle.write(dst/file,'models_kfunc/'+file)
    for name in ('kpredict.py','models_kfunc/manifest.json','models_kfunc/README.md'):
        bundle.write(root/name,name)
with tempfile.TemporaryDirectory() as temp, ZipFile(root/'k4_inference.zip') as bundle:
    assert bundle.testzip() is None
    bundle.extractall(temp)
    subprocess.run([sys.executable,'-B','kpredict.py','models_kfunc/example.npz','result.npz'],cwd=temp,check=True)
    with np.load(Path(temp)/'result.npz') as got,np.load(dst/'reference.npz') as ref:
        for key in ('expression24','function'):
            np.testing.assert_allclose(got[key],ref[key],atol=1.e-5)
        np.testing.assert_array_equal(got['function_names'],ref['function_names'])
        print('OK',got['expression24'].shape,got['function'].shape)
