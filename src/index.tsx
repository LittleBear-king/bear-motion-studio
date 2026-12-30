import React from 'react';
import {AbsoluteFill, Composition, OffthreadVideo, Sequence, interpolate, registerRoot, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import {ThreeCanvas} from '@remotion/three';
import spec from './demo.json';
import {timeline} from './timeline.mjs';

const palette={background:'#0b111e',card:'#121d2c',accent:'#77d9e7',text:'#e8f3f7',muted:'#8ca4b6'};
const shared: React.CSSProperties={fontFamily:'Noto Sans CJK SC, sans-serif',color:palette.text};
const Header:React.FC<{tag:string,title:string,description:string}>=({tag,title,description})=>(
  <div style={{position:'absolute',top:52,left:72,right:72}}>
    <div style={{fontSize:20,color:palette.accent,letterSpacing:3,fontWeight:700}}>{tag}</div>
    <div style={{fontSize:42,fontWeight:800,marginTop:12}}>{title}</div>
    <div style={{fontSize:21,color:palette.muted,marginTop:12}}>{description}</div>
  </div>
);
const Footer:React.FC<{text:string}>=({text})=><div style={{position:'absolute',bottom:38,left:72,right:72,color:palette.muted,fontSize:17,borderTop:'1px solid #334455',paddingTop:15,display:'flex',justifyContent:'space-between'}}><span>BEAR MOTION STUDIO</span><span>{text}</span></div>;

const Technical:React.FC=()=>{
  const f=useCurrentFrame();
  const {fps}=useVideoConfig();
  const t=f/fps;
  const yaw=interpolate(f,[0,149],[0,Math.PI*1.5],{extrapolateRight:'clamp'});
  return <AbsoluteFill style={{...shared,background:palette.background}}>
    <div style={{position:'absolute',top:210,left:75,width:650,height:410,border:'1px solid #263a4b',borderRadius:16,overflow:'hidden'}}>
      <ThreeCanvas width={650} height={410} camera={{position:[4,3,5],fov:42}} style={{background:palette.card}}>
        <ambientLight intensity={0.8}/>
        <directionalLight position={[3,5,4]} intensity={2}/>
        <gridHelper args={[8,16,'#516779','#253544']} position={[0,-1.05,0]}/>
        <axesHelper args={[2.2]}/>
        <group rotation={[0.25,yaw,0.08]}>
          <mesh><boxGeometry args={[1.6,1.6,1.6]}/><meshStandardMaterial color="#2c7f96" metalness={.35} roughness={.35}/></mesh>
          <mesh scale={1.005}><boxGeometry args={[1.6,1.6,1.6]}/><meshBasicMaterial color="#b2f5f4" wireframe/></mesh>
          <mesh position={[.8,.8,.8]}><sphereGeometry args={[.075,20,20]}/><meshBasicMaterial color="#f7d17a"/></mesh>
        </group>
      </ThreeCanvas>
    </div>
    <Header tag="01 / PROCEDURAL 3D" title="物体与坐标系" description="同一几何体，以固定帧时间计算旋转，逐帧可复现。"/>
    <div style={{position:'absolute',left:778,top:224,right:84}}>
      <div style={{fontSize:25,fontWeight:700,color:palette.accent}}>旋转角度</div>
      <div style={{fontSize:72,fontWeight:800,fontVariantNumeric:'tabular-nums'}}>{(yaw*180/Math.PI).toFixed(1)}°</div>
      <div style={{height:8,borderRadius:4,background:'#253544',overflow:'hidden',marginTop:22}}><div style={{height:8,width:`${100*f/149}%`,background:palette.accent}}/></div>
      <p style={{fontSize:22,lineHeight:1.7,color:palette.muted}}>每一帧由时间轴确定，而不是依赖浏览器实时播放速度。</p>
      <div style={{fontSize:22,fontFamily:'monospace',color:'#f7d17a'}}>t = {t.toFixed(2)} s</div>
    </div>
    <Footer text="Three.js · Remotion / 固定帧序列"/>
  </AbsoluteFill>;
};

const Head:React.FC=()=> <AbsoluteFill style={{...shared,background:palette.background}}>
  <div style={{position:'absolute',top:210,left:68,width:414,height:414,borderRadius:16,overflow:'hidden',border:'1px solid #263a4b'}}>
      <OffthreadVideo src={staticFile('head.mp4')} style={{width:'100%',height:'100%',objectFit:'contain'}} muted/>
  </div>
  <Header tag="02 / PARAMETRIC HUMAN" title="参数化人头 · GNM v4" description="固定虚构身份，转头与笑容独立驱动。"/>
  <div style={{position:'absolute',left:540,top:238,right:85}}>
    <div style={{fontSize:28,fontWeight:700,color:palette.accent}}>真实模型几何</div>
    <div style={{fontSize:56,fontWeight:800,marginTop:18}}>17,821</div>
    <div style={{fontSize:22,color:palette.muted}}>顶点 / 35,324 三角面</div>
    <p style={{fontSize:22,lineHeight:1.7,color:palette.muted}}>CUDA 渲染结合固定种子的语义表情。当前是基础着色预览，下一步为皮肤细节和口型。</p>
  </div>
  <Footer text="GNM v4 · Mitsuba CUDA / 合成人物，无真人输入"/>
</AbsoluteFill>;

const Video:React.FC=()=> <AbsoluteFill>{timeline(spec).map(scene=>
  <Sequence key={scene.id} from={scene.from} durationInFrames={scene.frames} name={scene.id}>{scene.id==='technical'? <Technical/>:<Head/>}</Sequence>)}</AbsoluteFill>;
registerRoot(()=> <Composition id="BearMotion" component={Video} durationInFrames={timeline(spec).reduce((n,s)=>n+s.frames,0)} fps={spec.fps} width={spec.width} height={spec.height}/>);
