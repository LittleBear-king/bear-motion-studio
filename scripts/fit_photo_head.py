"""Run Google GNM Prediction on an authorized local reference image.

Pipeline structure adapted from Google LLC, GNM examples/fit_gnm_to_image.py
(2026, Apache-2.0). Retain numeric fitted outputs, not only an overlay.
Generated reference images are not measurements of any real person.
"""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module
from gnm.prediction.fitter import first_order_fitter, forward, sample_data_loader
from gnm.prediction.fitter import parameters as parameters_module
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box, gmr as gmr_processor, intrinsics, landmark_weights, landmarks as landmarks_processor, pipeline, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_jax, gnm_numpy

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--dest",type=Path,required=True)
    p.add_argument("--landmarks",choices=("edge_xxs","vit_large"),default="vit_large")
    a=p.parse_args()
    if not a.input.exists():raise FileNotFoundError(a.input)
    sample=sample_data_loader.load_sample(str(a.input.resolve()))
    if sample.scenario not in (scenario.Scenario.SINGLE_PERSON_IMAGE,scenario.Scenario.SINGLE_PERSON_IMAGES):raise ValueError("Need a single face reference or same-person image set")
    multi=sample.scenario==scenario.Scenario.SINGLE_PERSON_IMAGES
    version=gnm_numpy.GNMMajorVersion.V4;variant=gnm_numpy.GNMVariant.HEAD
    lm=landmarks.LandmarkModel.from_remote(version=version,variant=variant,preset=catalog.LandmarkModelPreset(a.landmarks))
    gm=gmr.GMRModel.from_remote(version=version,variant=variant,preset=catalog.GMRModelPreset.VIT_LARGE,signature="inference_with_camera_to_image")
    model=gnm_loader.load_gnm_from_remote(gnm_numpy.GNM,version=version,variant=variant)
    mj=gnm_jax.GNM.from_gnm(model)
    builder=collection_builder.CollectionBuilder.from_scenario(sample.scenario,gnm_np=model,image_processor=sample.image_processor)
    fn=lambda pars,obs: forward.landmark_fitting_forward(gnm_jnp=mj,parameters=pars,collection=obs)
    fitter=first_order_fitter.FirstOrderFitter(stages=presets.same_person_preset() if multi else presets.single_image_preset(),forward_fn=fn,losses=face_losses.build_face_loss(gnm_np=model),verbose=False)
    proc=pipeline.ProcessorPipeline(processors=(builder.processors[0],box.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=lm)),
               landmarks_processor.DenseLandmarksProcessor(model=lm,refinement_steps=0),*builder.processors[1:],
               landmark_weights.OutOfFrameWeightsProcessor(),intrinsics.IntrinsicsFromImageSizeProcessor(),
               gmr_processor.GMRProcessor(model=gm,gnm_np=model),pnp_initializer.GNMPnPInitializer(gnm_np=model),fitter))
    obs,pars=proc.process(collection_module.Collection(),parameters_module.FittingParameters())
    computed=fn(pars,obs)
    identity=np.array(pars.gnm.identity.value).reshape(-1,model.identity_dim)[0]
    expressions=np.array(pars.gnm.expression.value).reshape(-1,model.expression_dim)
    vertices=np.array(computed.vertices).reshape(-1,len(model.template_vertex_positions),3)
    projections=np.array(computed.camera.project(computed.vertices)).reshape(-1,len(model.template_vertex_positions),2)
    cameras=np.array(computed.camera.world_to_camera_matrix).reshape(-1,4,4)
    if not all(np.isfinite(x).all() for x in (projections,identity,vertices)):raise ValueError("Invalid fitted output")
    paths=list(sample.media_paths)
    if len(vertices)!=len(paths):raise ValueError("Fitter/image count mismatch")
    for i,source in enumerate(paths):
        path=Path(str(source));width,height=Image.open(path).size
        dest=a.dest/path.with_suffix(".npz").name if multi else a.dest
        dest.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest,identity=identity,expression=expressions[i],vertices=vertices[i],
                            projection=projections[i],camera=cameras[i if len(cameras)>1 else 0],
                            faces=model.triangles,image_size=np.array([width,height]),
                            image_sha256=np.array(hashlib.sha256(path.read_bytes()).hexdigest()))
        print(json.dumps({"image":path.name,"identity_components":len(identity),"vertices":len(vertices[i]),
          "image_size":[width,height],"projection_bounds":[projections[i].min(0).tolist(),projections[i].max(0).tolist()],
          "shared_identity":multi,"scope":"Synthetic reference fit; not physical scan or exact photographic reproduction"},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
