<div align="center">
  <br />
    <a href="https://suit-yourself.netlify.app">
      <img src="images/banner.png" alt="Suit Yourself banner">
    </a>
  <br />
  <div>
    <img src="https://img.shields.io/badge/-Three.js-black?style=for-the-badge&logoColor=white&logo=threedotjs&color=000000" alt="threejs" />
    <img src="https://img.shields.io/badge/-scikit--learn-black?style=for-the-badge&logoColor=white&logo=scikitlearn&color=F7931E" alt="scikit-learn" />
    <img src="https://img.shields.io/badge/-LightGBM-black?style=for-the-badge&logoColor=white&color=3BA55C" alt="lightgbm" />
    <img src="https://img.shields.io/badge/-pandas-black?style=for-the-badge&logoColor=white&logo=pandas&color=150458" alt="pandas" />
    <img src="https://img.shields.io/badge/-JavaScript-black?style=for-the-badge&logoColor=white&logo=javascript&color=F7DF1E" alt="javascript" />
    <img src="https://img.shields.io/badge/-Jupyter-black?style=for-the-badge&logoColor=white&logo=jupyter&color=F37626" alt="jupyter" />
  </div>

  <h3 align="center">Suit Yourself</h3>

   <div align="center">
A 3D fitting room: set a mannequin to your height, weight and proportions using a body model trained on 6,068 measured people, then try on H&M clothes from a rail that learns your taste.
    </div>
</div>
<br/>

**Dataset(s)** 🗃️
- [ANSUR II](https://www.openlab.psu.edu/ansur2/) (US Army, 2012): 93 body measurements for 4,082 men and 1,986 women. Public domain.
- [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) (Kaggle): products, purchases and photos
- [MakeHuman](https://github.com/makehumancommunity/makehuman): the open-source human base mesh and shape targets (CC0), used for the 3D body
- [MakeHuman community asset packs](https://static.makehumancommunity.org/assets/assetpacks.html): 23 garments (CC0 and CC BY; authors credited on the How it works page)

## What's in it
- **`analysis.ipynb`**: the full walkthrough, written for someone who hasn't seen either dataset. It builds the body model, reads garment details from product descriptions, and builds and evaluates the search.
- **The web app** (`web/`): a three-page site.
  - **Fitting room**: a Three.js mannequin with height, weight and proportion sliders, a clothes rail with search, and colour options for every piece.
  - **How it works**: the models and results in plain words.

## How it works
1. **Body model.** Height and weight explain 60 to 95% of each body measurement. A log-linear model per body frame predicts twelve measurements to within 1.8 cm on average (an average body is off by 4.4 cm, and LightGBM does no better than the straight line).
2. **3D body.** MakeHuman's women's and men's meshes are measured the way ANSUR II measured people, and each shape target's effect on each measurement recorded (`src/build_body.py`). In the browser, a regularised least-squares fit blends the targets until the mesh matches the predicted measurements.
3. **Proportion sliders.** What's left after height and weight is body shape. Each slider sets one measurement in standard deviations, and the others follow by conditioning a multivariate normal on the leftovers, so longer legs bring longer arms and a higher waist.
4. **Garments.** Eight garment shapes cover 79% of adult H&M purchases. Sleeve length, hem length and fit come from the product descriptions. Each product is shown with the closest of 23 MakeHuman garment models, which are bound to the body mesh (.mhclo) and follow it as it changes shape, in the colour read from the product photo. The arms are lowered from MakeHuman's A pose with linear blend skinning.
5. **Search.** Typo fixing (edit distance), a slang list ("jumper", "trackies", "cardi") and BM25.
6. **Rail.** Ranked by [Ariadne](https://github.com/thebugged/ariadne)'s item vectors: your taste is the fading average of what you've tried on, mixed with popularity.

Search results on 36 test queries (share of the top ten that are correct):

| Queries | Plain keyword search | Suit Yourself |
|---|---|---|
| In H&M's words | 0.88 | 0.87 |
| Slang | 0.32 | **0.92** |
| With a typo | 0.12 | **0.87** |

## Setup & Installation
**Prerequisites**

Ensure the following are installed;
- [Git](https://git-scm.com/)
- [Python 3.10+](https://www.python.org/downloads/)
- [Jupyter Notebook](https://jupyter.org/install) (or install the Jupyter extension on [Visual Studio Code](https://code.visualstudio.com/)) to open `analysis.ipynb`

<br/>
To set up this project locally, follow these steps:

1. Clone the repository:
```shell
git clone https://github.com/thebugged/suit-yourself.git
```

2. Change into the project directory:
```shell
cd suit-yourself
```

3. Install the required dependencies (only needed for the notebook):
```shell
pip install -r requirements.txt
```

4. The ANSUR II files are in `data/`. For the H&M sections, download the dataset from [Kaggle](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data) and convert it with [Ariadne](https://github.com/thebugged/ariadne)'s notebook, so `data/hm/` holds `parquet/` and `images/`.
<br/>

## Running the application
1. The site loads its data with `fetch`, so serve it rather than opening the HTML directly:
```shell
cd web
python3 -m http.server 8000
```
The application will be available in your browser at http://localhost:8000.

2. To see how the models were built, open and run `analysis.ipynb`.

3. To rebuild the product photos and garment colours after re-running the notebook:
```shell
python src/make_photos.py
```

4. To rebuild the 3D body and clothes, download the MakeHuman asset packs (system assets, shirts01-02, pants01-02, dress01, skirts01-02) into `data/mh_assets/ex/`, then:
```shell
git clone --depth 1 https://github.com/makehumancommunity/makehuman.git data/makehuman-src
python src/build_body.py data/makehuman-src/makehuman/data
```

## Limits
- ANSUR II measured soldiers, who are younger and fitter than the general public. The model is least tested above a BMI of about 38.
- There are two body frames, because the data records two sexes.
- The mannequin shows a garment's shape and colour, not its print, fabric or drape. Very large bodies are matched only approximately by the mesh.
- The slang list is hand-written and English-only, and the test queries were written by the same person, so the slang score is optimistic for words not on the list.
