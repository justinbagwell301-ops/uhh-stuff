import sys, subprocess, re, os
a, b, c = sys.argv[1], sys.argv[2], sys.argv[3]; tag = f'/tmp/cl_{a}_{b}_{c}'
env = dict(os.environ, PYTHONPATH='/home/user/work/py')
subprocess.run(['python3', '/home/user/work/py/collar2.py', '/home/user/work/v21a.glb', tag + '.glb', a, b, c], env=env, capture_output=True)
subprocess.run(['python3', '/home/user/work/py/posed.py', tag + '.glb', tag + '_d.glb', '70'], env=env, capture_output=True)
s = subprocess.run(['python3', '/home/user/work/py/measure_side.py', tag + '_d.glb'], env=env, capture_output=True, text=True).stdout
f = subprocess.run(['python3', '/home/user/work/py/measure_collar.py', tag + '_d.glb'], env=env, capture_output=True, text=True).stdout
side = [float(x) for x in re.findall(r'move collar back by (-?[\d.]+)', s)]
front = float(re.findall(r'lower the front collar by (-?[\d.]+)', f)[0])
err = (front ** 2 + sum(x ** 2 for x in side) / max(1, len(side))) ** 0.5
print(f'a={a} b={b} cap={c} front {front:+.3f} side {" ".join(f"{x:+.3f}" for x in side)}  rms {err:.3f}', flush=True)
