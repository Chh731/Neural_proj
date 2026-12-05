FROM ghcr.io/prefix-dev/pixi:latest

WORKDIR /app

COPY pixi.toml pixi.lock pyproject.toml README.md LICENSE ./
RUN pixi install --locked

COPY src ./src
COPY 01_cell_preparation ./01_cell_preparation
COPY 02_network_generation ./02_network_generation
COPY 03_network_analysis ./03_network_analysis
COPY 04_graph_and_param_extraction ./04_graph_and_param_extraction
COPY 05_network_animation ./05_network_animation
COPY 06_stimuli_simulation ./06_stimuli_simulation
COPY 07_nest_simulation ./07_nest_simulation
COPY 08_pynn_mean_field ./08_pynn_mean_field
COPY channel_files ./channel_files
COPY synapses_files ./synapses_files
COPY yaml ./yaml

RUN pixi run python -m pip install -e . --no-deps --no-build-isolation

ENV PYNML_ROOT=/app
EXPOSE 8080

CMD ["pixi", "run", "pynml-server", "--host", "0.0.0.0", "--port", "8080"]
