# 3D PLY Augmentation Pipeline

# to-do

1. replace hard-coded filenames
2. add comments to code
3. add exclusions to augmentation strategies in a scalable manner
4. stop looking for hardcoded gaming chair file. specify the filename as a param.
5. add instructions on how to run entrypoint and send spz files to it.

## setup

```sh
# install uv
pip install uv

# install cmake
brew install cmake

# create and activate venv
uv venv
source .venv/bin/activate

# install dependencies
uv pip install -e .

# generate .ply file
python -m commons.three_d_gen.entrypoint

# display .ply
python commons/three_d_gen/gsplat_ply_viewer.py
```

## Architecture

The POST endpoint expects one SPZ file (compressed PLY) and an array of integers, such that the SPZ asset goes through the number of augmentations represented by each element of the array independently.

Once completed, the endpoint returns the augmented SPZ and an int that represents the number of augmentations that the SPZ has gone through.

The route logic is in `commons/routes/three_d_gen_endpoint.py`. Note that the GET call is used for testing where the test SPZ is in the `test_assets` directory.

The general augmentation pipeline is as follows:

1. Once POST request is received,`augmentation_strategy_generator` will generate the augmentation config to be executed. (There is a basic logic to exclude certain find/attack combo)
2. Each augmentation step is a combination of `find` and `attack`. `find` determines what Gaussians to be augmented, while `attack` determines how the Gaussians is augmented.
3. `augmentation_strategy_executor` will execute the augmentation config above according to the params applied in `config.py`.

## Contributing

In order to add new `find`/`attack` methods, please ensure the following:

- Keep the return signature of `find` and `attack` methods consistent, i.e. `find` to always return an `np.ndarray` containing the positions of Gaussians to be augmented and `attack` to always return `o3d.t.geometry.PointCloud`
- Add and configure the params in `config.py`.
- To remove certain augmentation methods, comment the methods in `config.py`.

## TODO

### T1

- [ ] Need to properly handle temp assets to support multiple augmentations at the same time (perhaps with uuid of the request) (right now, the code saves the temp files with the same filename which may introduce race conditions or unintended read/writes)
- [ ] Need to complete the logic for excluding certain find/attack combinations because some do not make sense e.g. find smooth points + invert gaussian orientation

### T2

- [ ] Link up the ply preview with dojo-ui spz rendering webflow instead of the current ply viewer
- [ ] Might need to rethink how the RNG seed is used and passed, especially the use of `seed_needed` in `config.py`

## Question

- Should the augmentations be dependent on the previous augmentation? Initially avoided this to prevent computational analysis to determine the augmentation progression.
