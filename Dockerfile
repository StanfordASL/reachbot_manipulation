# ReachBot manipulation (IROS 2024): headless CPU demo without MOSEK.
#
# Build:  docker build -t reachbot:demo .
# Run:    docker run --rm reachbot:demo
#         (about 3 minutes; append "python docker/demo/run_demo.py --all" for all our checks)
# Other experiments (stored_stances.py, monte_carlo.py, manip_sim.py), for example:
#         docker run --rm reachbot:demo python docker/demo/manip_sim.py
#
# The planners ask CVXPY for MOSEK, which needs a licence. The package is not
# installed here; docker/demo/free_solver.py redirects those calls to HiGHS or SCIP.
FROM python:3.10-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential libgomp1 \
 && rm -rf /var/lib/apt/lists/*

ENV MAKEFLAGS=-j2 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 MPLBACKEND=Agg PYTHONUNBUFFERED=1
RUN pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.8.4
RUN pip install cvxpy==1.6.0 ecos==2.0.14 clarabel==0.9.0 highspy==1.9.0 pyscipopt==5.2.1
RUN pip install pybullet==3.2.6
RUN pip install tqdm==4.67.1 pytransform3d==3.6.0 ipython==8.31.0 pyyaml==6.0.2 pytest==8.3.4

# The directory name matters: the code checks that it runs from ".../reachbot_manipulation"
WORKDIR /opt/reachbot_manipulation
COPY . .
RUN pip install --no-deps -e . \
 && useradd --create-home demo && chown -R demo artifacts
USER demo
CMD ["python", "docker/demo/run_demo.py"]
