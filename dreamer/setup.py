from setuptools import setup, find_packages

setup(
    name="dreamer",
    version="1.0",
    packages=find_packages(),
    package_data={"dreamer": ["configs.yaml"]},
)
