from roboflow import Roboflow

API_KEY = "lo1in8nGW6D69a4pVz6g"

rf = Roboflow(api_key=API_KEY)

workspace = rf.workspace("juans-workspace-btbve")
project = workspace.project("ad-astra-d64rm")

print("Workspace carregado.")
print("Projeto carregado.")

version = project.version(1)

print("Versão carregada:", version)

model = version.model

print("Modelo carregado:", model)