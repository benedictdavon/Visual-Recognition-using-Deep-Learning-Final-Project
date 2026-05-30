from setuptools import find_packages, setup

setup(
    name="detectron2-shim",
    version="0.0.1",
    packages=find_packages(),
    description="Minimal Detectron2 compatibility shim for HuBMAP training on Windows.",
)
