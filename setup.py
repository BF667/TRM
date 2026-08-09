"""
Setup script for TRM (Train from Scratch)
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8") if (this_directory / "README.md").exists() else ""

setup(
    name="trm-train",
    version="1.0.0",
    author="TRM Team",
    author_email="trm@example.com",
    description="Train LLMs from scratch with ease - Simple, powerful, no stress",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/trm-team/trm",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "pyyaml>=6.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=4.0",
            "black>=23.0",
            "isort>=5.12",
            "flake8>=6.0",
        ],
        "hf": [
            "datasets>=2.14.0",
        ],
        "logging": [
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
        ],
        "all": [
            "datasets>=2.14.0",
            "wandb>=0.15.0",
            "tensorboard>=2.13.0",
            "accelerate>=0.24.0",
            "deepspeed>=0.11.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "trm=trm.cli:main",
        ],
    },
    keywords=[
        "llm", "language-model", "training", "transformers", 
        "gpt", "from-scratch", "machine-learning", "nlp",
        "pytorch", "huggingface"
    ],
    project_urls={
        "Bug Reports": "https://github.com/trm-team/trm/issues",
        "Source": "https://github.com/trm-team/trm",
        "Documentation": "https://github.com/trm-team/trm#readme",
    },
)
