#!/usr/bin/env python
# -*- coding: utf-8 -*-

from setuptools import setup, find_packages
from pathlib import Path


def calculate_version():
    version_file = Path("datacleaner/_version.py").read_text(encoding="utf-8").split("\n")
    version_line = list(filter(lambda x: "__version__" in x, version_file))[0]
    version = version_line.split("'")[1]
    return version


package_version = calculate_version()

this_directory = Path(__file__).parent
long_description = """
A Python tool that automatically cleans data sets and readies them for analysis.

Contact
=============

If you have any questions or comments about datacleaner, please feel free to contact me via:

E-mail: krrahulchaudhary2005@gmail.com



This project is hosted at https://github.com/rhiever/datacleaner
"""

setup(
    name="datacleaner",
    version=package_version,
    author="krrahulchaudhary2005@gmail.com",
    author_email="rso@randalolson.com",
    packages=find_packages(),
    url="https://github.com/rhiever/datacleaner",

    # Modern license declaration
    license="MIT",

    entry_points={
        "console_scripts": [
            "datacleaner=datacleaner:main",
        ]
    },

    description="A Python tool that automatically cleans data sets and readies them for analysis.",
    long_description=long_description,
    long_description_content_type="text/plain",

    zip_safe=True,

    install_requires=[
        "pandas>=1.5.0",
        "scikit-learn>=1.2.0",
    ],

    python_requires=">=3.8",

    classifiers=[
        "Intended Audience :: Developers",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",

        "License :: OSI Approved :: MIT License",

        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3 :: Only",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",

        "Topic :: Utilities",
        "Topic :: Software Development :: Libraries",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],

    keywords=[
        "data cleaning",
        "csv",
        "machine learning",
        "data analysis",
        "data engineering",
        "preprocessing",
    ],
)
