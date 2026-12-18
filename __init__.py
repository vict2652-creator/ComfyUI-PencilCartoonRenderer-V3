import os
from contextlib import ExitStack
import numpy as np
import torch

class PencilCartoonRendererV3:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'images': ('IMAGE',), 'max_characters': ('INT', {'default': 5, 'min': 1, 'max': 10}), 'head_size': ('FLOAT', {'default': 1.4, 'min': .6, 'max': 2., 'step': .1}), 'expression_gain': ('FLOAT', {'default': 2.5, 'min': .5, 'max': 4., 'step': .1}), 'line_width': ('INT', {'default': 3, 'min': 1, 'max': 12}), 'smoothing': ('FLOAT', {'default': .35, 'min': 0., 'max': .9, 'step': .05}), 'paper_texture': ('FLOAT', {'default': .35, 'min': 0., 'max': 1., 'step': .05}), 'pencil_shading': ('FLOAT', {'default': .65, 'min': 0., 'max': 1., 'step': .05})}}
    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'render'
    CATEGORY = 'animation/stick figure'
    def render(self, images, max_characters, head_size, expression_gain, line_width, smoothing, paper_texture, pencil_shading):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        from scipy.optimize import linear_sum_assignment
        model = os.path.join(os.path.dirname(__file__), 'pose_landmarker_lite.task')
        if not os.path.isfile(model):
            raise RuntimeError('Missing pose_landmarker_lite.task. See README.txt for model download.')
        n,h,w,c = images.shape
        output = torch.empty((n,h,w,3), dtype=torch.float32, device='cpu')
        tracks = {}
        rng = np.random.default_rng(42)
        grain = rng.normal(0, 10, (h,w)).astype(np.float32)
        yy,xx = np.indices((h,w))
        hatch = ((xx+2*yy)%9==0).astype(np.float32)*12
        next_id = 0
        def point(v): return tuple(np.rint(v).astype(int))
        def anchor(a): return np.mean(a[[11,12,23,24],:2],axis=0)
        opts = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), running_mode=vision.RunningMode.IMAGE, num_poses=max_characters, min_pose_detection_confidence=.4, min_pose_presence_confidence=.4)
        with ExitStack() as stack:
            pose = stack.enter_context(vision.PoseLandmarker.create_from_options(opts))
            face = None
            try:
                face_model = os.path.join(os.path.dirname(__file__), 'face_landmarker.task')
                face_opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=face_model), running_mode=vision.RunningMode.IMAGE, num_faces=1, min_face_detection_confidence=.4, min_face_presence_confidence=.4)
                face = stack.enter_context(vision.FaceLandmarker.create_from_options(face_opts))
                print('[Cartoon V3] Face Landmarker ready')
            except Exception as exc:
                print('[Cartoon V3] Face initialization failed; using body-only fallback:', str(exc)[:500])
            for i in range(n):
                rgb = np.ascontiguousarray((images[i].detach().cpu().numpy().clip(0,1)*255).astype(np.uint8))
                result = pose.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                detections = [np.array([[v.x*w,v.y*h,v.visibility or 0] for v in person]) for person in result.pose_landmarks]
                ids = list(tracks)
                assigned = {}
                if ids and detections:
                    costs = np.array([[np.linalg.norm(anchor(tracks[k][0])-anchor(a)) for a in detections] for k in ids])
                    rows,cols = linear_sum_assignment(costs)
                    for r,j in zip(rows,cols):
                        if costs[r,j] < .20*np.hypot(w,h): assigned[j]=ids[r]
                for k in ids:
                    if k not in assigned.values():
                        a,b,miss = tracks[k]
                        if miss >= 4: del tracks[k]
                        else: tracks[k]=(a,b,miss+1)
                # Stylize the entire original scene, preserving visible furniture and occlusions.
                smooth = cv2.bilateralFilter(rgb, 7, 45, 45)
                quant = ((smooth.astype(np.int16)//24)*24+12).clip(0,255).astype(np.uint8)
                gray = cv2.cvtColor(smooth,cv2.COLOR_RGB2GRAY)
                edges = cv2.adaptiveThreshold(cv2.medianBlur(gray,5),255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,9,5)
                canvas = (quant.astype(np.float32)*(.48+.52*edges[:,:,None]/255)).clip(0,255).astype(np.uint8)
                for j,a in enumerate(detections):
                    k=assigned.get(j)
                    if k is None:
                        k=next_id; next_id+=1
                    old=tracks.get(k)
                    if old is not None: a[:,:2]=smoothing*old[0][:,:2]+(1-smoothing)*a[:,:2]
                    # Crop around this pose's head, then detect its face independently.
                    center=a[0,:2]; span=max(16,np.linalg.norm(a[7,:2]-a[8,:2])*1.6,np.linalg.norm(a[11,:2]-a[12,:2])*.55)
                    x0=max(0,int(center[0]-span)); x1=min(w,int(center[0]+span)); y0=max(0,int(center[1]-span)); y1=min(h,int(center[1]+span))
                    b=None
                    if face is not None and a[0,2]>.35 and x1-x0>12 and y1-y0>12:
                        try:
                            crop = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y1,x0:x1]))
                            f = face.detect(crop)
                            if f.face_landmarks and len(f.face_landmarks[0]) >= 455:
                                candidate=np.array([[v.x*(x1-x0)+x0,v.y*(y1-y0)+y0] for v in f.face_landmarks[0]])
                                if np.isfinite(candidate).all() and np.linalg.norm(candidate[1]-center)<span*.65: b=candidate
                        except Exception as exc:
                            print('[Cartoon V3] Face detection failed; using body-only fallback:', str(exc)[:500])
                            face = None
                    if b is not None and old is not None and old[1] is not None: b=smoothing*old[1]+(1-smoothing)*b
                    tracks[k]=(a,b,0)
                    ink=(25,22,20)
                    def sample(pt, radius=5):
                        x,y=point(pt); x=int(np.clip(x,0,w-1)); y=int(np.clip(y,0,h-1))
                        patch=rgb[max(0,y-radius):min(h,y+radius+1),max(0,x-radius):min(w,x+radius+1)]
                        return tuple(int(v) for v in np.median(patch.reshape(-1,3),axis=0))
                    skin=sample((b[1]+b[205])/2 if b is not None else a[0,:2],3)
                    shoulder=(a[11,:2]+a[12,:2])/2; hip=(a[23,:2]+a[24,:2])/2
                    shirt=sample(shoulder*.65+hip*.35); pants=sample(hip*.7+a[25,:2]*.3)
                    hair=sample(b[10]+(b[10]-b[152])*.10,3) if b is not None else None
                    sw=max(8,np.linalg.norm(a[11,:2]-a[12,:2])); lw=max(1,line_width)
                    def line(x,y): cv2.line(canvas,point(x),point(y),ink,lw,cv2.LINE_AA)
                    def ellipse(center,axes,filled=False): cv2.ellipse(canvas,point(center),tuple(max(1,int(v)) for v in axes),0,0,360,ink,-1 if filled else max(1,lw//2),cv2.LINE_AA)
                    def limb(x,y,col,width):
                        width=max(2,int(width)); cv2.line(canvas,point(x),point(y),ink,width+2*lw,cv2.LINE_AA); cv2.line(canvas,point(x),point(y),col,width,cv2.LINE_AA)
                    for root,mid,end in [(23,25,27),(24,26,28),(11,13,15),(12,14,16)]:
                        arm=root in (11,12)
                        if min(a[root,2],a[mid,2])>.55: limb(a[root,:2],a[mid,:2],skin if arm else pants,sw*(.15 if arm else .24))
                        if min(a[mid,2],a[end,2])>.55:
                            limb(a[mid,:2],a[end,:2],skin if arm else pants,sw*(.12 if arm else .22))
                            if arm:
                                cv2.circle(canvas,point(a[end,:2]),max(3,int(sw*.09)),ink,-1,cv2.LINE_AA); cv2.circle(canvas,point(a[end,:2]),max(1,int(sw*.09)-lw),skin,-1,cv2.LINE_AA)
                    if min(a[11,2],a[12,2],a[23,2],a[24,2])>.55:
                        poly=np.array([a[t,:2] for t in (11,12,24,23)],np.int32)
                        cv2.fillConvexPoly(canvas,poly,shirt,cv2.LINE_AA); cv2.polylines(canvas,[poly],True,ink,lw,cv2.LINE_AA)
                    if b is not None or a[0,2]>.5:
                        center=(b[10]+b[152])/2 if b is not None else a[0,:2]
                        base=np.linalg.norm(b[10]-b[152])*.55 if b is not None else np.linalg.norm(a[11,:2]-a[12,:2])*.35
                        r=float(np.clip(base*head_size,12,min(w,h)*.4))
                        if a is not None and min(a[11,2],a[12,2])>.35: line(shoulder,center)
                        jaw=0 if b is None else float(np.clip(np.linalg.norm(b[13]-b[14])/max(1,np.linalg.norm(b[234]-b[454]))*expression_gain,0,.5))
                        stretch=1+jaw*.35
                        axes=(max(1,int(r/stretch**.5)),max(1,int(r*stretch)))
                        cv2.ellipse(canvas,point(center),axes,0,0,360,skin,-1,cv2.LINE_AA)
                        cv2.ellipse(canvas,point(center),axes,0,0,360,ink,line_width,cv2.LINE_AA)
                        if hair is not None and np.linalg.norm(np.array(hair)-np.array(skin))>35:
                            cv2.ellipse(canvas,point(center),axes,0,195,345,hair,-1,cv2.LINE_AA)
                            cv2.ellipse(canvas,point(center),axes,0,195,345,ink,max(1,lw//2),cv2.LINE_AA)
                        for side,eye_ids in [(-1,(33,133,159,145,105)),(1,(362,263,386,374,334))]:
                            x,y=center+np.array([side*.36*r,-.15*r]); opening=.22; brow=.2; tilt=0
                            if b is not None:
                                l,q,u,d,brow_idx=eye_ids; ew=max(1,np.linalg.norm(b[l]-b[q])); opening=np.clip(np.linalg.norm(b[u]-b[d])/ew*expression_gain,.025,.65); brow=np.clip((b[u,1]-b[brow_idx,1])/ew*expression_gain,.05,.7); tilt=np.clip((b[brow_idx,1]-b[u,1])/ew,-.5,.5)
                            ey=max(1,r*opening*.85); ellipse((x,y),(.22*r,ey)); ellipse((x,y),(max(1,.065*r),max(1,min(ey*.65,.09*r))),True)
                            by=y-ey-r*(.08+brow*.22); line((x-.23*r,by+side*tilt*r*.18),(x+.23*r,by-side*tilt*r*.18))
                        mouth_open=.025; mouth_width=.27; smile=0
                        if b is not None:
                            fw=max(1,np.linalg.norm(b[234]-b[454])); mouth_open=np.clip(np.linalg.norm(b[13]-b[14])/fw*expression_gain,.015,.38); mouth_width=np.clip(np.linalg.norm(b[61]-b[291])/fw*.85,.16,.43); smile=np.clip(((b[13,1]+b[14,1])/2-(b[61,1]+b[291,1])/2)/fw*expression_gain,-.16,.16)
                        mx,my=center+np.array([0,.37*r]);
                        if mouth_open>.045:
                            ellipse((mx,my),(mouth_width*r,mouth_open*r),True)
                            if mouth_open>.12:
                                cv2.ellipse(canvas,point((mx,my-mouth_open*r*.45)),(max(1,int(mouth_width*r*.65)),max(1,int(mouth_open*r*.18))),0,0,360,(255,255,255),-1,cv2.LINE_AA)
                            if mouth_open>.24:
                                for side in (-1,1):
                                    for dy in (-.5,-.15):
                                        line(center+np.array([side*r*1.12,dy*r]),center+np.array([side*r*1.42,(dy-.15)*r]))
                        else:
                            pts=np.array([[mx+t*mouth_width*r,my+smile*r*(1-t*t)] for t in np.linspace(-1,1,17)],np.int32); cv2.polylines(canvas,[pts],False,(0,0,0),max(1,line_width//2),cv2.LINE_AA)
                texture = grain*paper_texture - hatch*pencil_shading*(1-canvas.mean(axis=2)/255)
                canvas = np.clip(canvas.astype(np.float32)+texture[:,:,None],0,255).astype(np.uint8)
                output[i]=torch.from_numpy(canvas).float().div_(255)
        return (output,)

NODE_CLASS_MAPPINGS={"PencilCartoonRendererV3":PencilCartoonRendererV3}
NODE_DISPLAY_NAME_MAPPINGS={"PencilCartoonRendererV3":"V3 Hand-Drawn Cartoon Scene"}

# V3.1 is registered alongside V3. No package installation or model download
# occurs at import or render time. Reuse the existing .task files.
from PIL import Image as PILImage, ImageDraw, ImageFilter
from scipy import ndimage as ndi

_RESAMPLE = PILImage.Resampling

def _resize(a, w, h, nearest=False):
    return np.asarray(PILImage.fromarray(a).resize((w, h), _RESAMPLE.NEAREST if nearest else _RESAMPLE.BILINEAR))

def _rgb8(a):
    return np.ascontiguousarray(np.clip(a * 255, 0, 255).astype(np.uint8))

def _pt(x):
    return tuple(np.rint(x).astype(int))

def _visible(a, *ids):
    return a is not None and all(a[i,2] >= .50 and np.isfinite(a[i,:2]).all() for i in ids)

def _unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-6)

def _tone(rgb, points, radius=3, mask=None):
    h,w = rgb.shape[:2]
    values=[]
    for pt in points:
        if not np.isfinite(pt).all(): continue
        x,y = _pt(pt)
        if not (0 <= x < w and 0 <= y < h): continue
        x0,x1=max(0,x-radius),min(w,x+radius+1)
        y0,y1=max(0,y-radius),min(h,y+radius+1)
        patch=rgb[y0:y1,x0:x1]
        if mask is not None:
            patch=patch[mask[y0:y1,x0:x1]]
        if patch.size: values.append(np.median(patch.reshape(-1,3),axis=0))
    return np.median(values,axis=0) if values else None

def _color(v):
    return tuple(np.clip(np.asarray(v),0,255).astype(int).tolist())

def _fallback_mask(a,b,h,w):
    """Conservative pose footprint when a model mask is absent.
    It cannot distinguish occluders. Use Protect Foreground for difficult scenes."""
    im=PILImage.new("L",(w,h)); d=ImageDraw.Draw(im)
    if a is not None:
        sw=float(np.linalg.norm(a[11,:2]-a[12,:2]))
        sw=float(np.clip(sw,12,min(h,w)*.6))
        if _visible(a,11,12,23,24):
            d.polygon([_pt(a[k,:2]) for k in (11,12,24,23)],fill=255)
        for u,v in ((11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28)):
            if _visible(a,u,v):
                width=max(4,int(sw*(.30 if u in (23,24,25,26) else .23)))
                d.line([_pt(a[u,:2]),_pt(a[v,:2])],fill=255,width=width)
        if _visible(a,0):
            x,y=a[0,:2]; r=max(9,sw*.43)
            d.ellipse((x-r,y-r*1.2,x+r,y+r*1.2),fill=255)
    if b is not None:
        lo=b[:468].min(axis=0); hi=b[:468].max(axis=0)
        center=(lo+hi)/2; rad=np.maximum((hi-lo)*.68,6)
        d.ellipse((*_pt(center-rad),*_pt(center+rad)),fill=255)
    return np.asarray(im)>0

def _mask_array(mask,h,w):
    try:
        a=np.asarray(mask.numpy_view(),dtype=np.float32).squeeze()
        if a.ndim!=2 or not a.size: return None
        if a.shape!=(h,w): a=_resize(a,w,h)
        return np.clip(np.nan_to_num(a),0,1)
    except Exception:
        return None

def _skin_and_clothes(rgb,a,b,person,previous):
    # Several interior cheek/forehead samples reduce dependence on one pixel.
    skin_points=[]; hair_points=[]
    if b is not None:
        for k in (50,101,205,280,330,425,151,4):
            skin_points.append(b[k]*.85+b[1]*.15)
        hair_points=[b[10]+(b[10]-b[152])*t for t in (.04,.13,.21)]
    elif _visible(a,0): skin_points=[a[0,:2]]
    skin=_tone(rgb,skin_points,3,person)
    shirt=pants=shoe=None
    if a is not None:
        shoulders=(a[11,:2]+a[12,:2])/2
        hips=(a[23,:2]+a[24,:2])/2
        if _visible(a,11,12):
            down=(hips-shoulders)*.25 if _visible(a,23,24) else np.array([0,max(5,np.linalg.norm(a[11,:2]-a[12,:2])*.28)])
            shirt=_tone(rgb,[shoulders+down,shoulders+down*1.7],4,person)
        if _visible(a,23,25): pants=_tone(rgb,[(a[23,:2]+a[25,:2])/2],3,person)
        if _visible(a,27,31): shoe=_tone(rgb,[(a[27,:2]+a[31,:2])/2],2,person)
    hair=_tone(rgb,hair_points,3,person)
    out={}
    defaults={'skin':np.array([190,151,120]),'shirt':np.array([91,128,164]),'pants':np.array([67,78,105]),'shoe':np.array([58,62,68])}
    for name,value in [('skin',skin),('shirt',shirt),('pants',pants),('shoe',shoe)]:
        old=previous.get(name) if previous else None
        out[name]=value if old is None and value is not None else defaults[name] if old is None else old if value is None else .85*old+.15*value
    old_hair=previous.get('hair') if previous else None
    if hair is not None and np.linalg.norm(hair-out['skin'])<32: hair=None
    out['hair']=hair if old_hair is None else old_hair if hair is None else old_hair*.9+hair*.1
    return out

def _fill_background(rgb,mask,plate=None):
    if not mask.any(): return rgb.copy()
    if plate is not None:
        out=rgb.copy(); out[mask]=plate[mask]; return out
    if mask.all():
        return np.full_like(rgb, np.median(rgb.reshape(-1,3),axis=0).astype(np.uint8))
    # Inpaint on a reduced canvas for large holes; preserve every unmasked pixel.
    try:
        import cv2
        h,w=mask.shape
        scale=min(1.0,320/max(h,w))
        sw,sh=max(1,round(w*scale)),max(1,round(h*scale))
        small=cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
        sm=cv2.resize(mask.astype(np.float32),(sw,sh),interpolation=cv2.INTER_AREA)>.02
        if sm.all(): raise ValueError("No unmasked pixels at reduced resolution")
        filled=cv2.inpaint(small,sm.astype(np.uint8)*255,5,cv2.INPAINT_TELEA)
        fill=cv2.resize(filled,(w,h),interpolation=cv2.INTER_LINEAR)
    except Exception:
        # Portable fallback, also used in the offline tests.
        idx=ndi.distance_transform_edt(mask,return_distances=False,return_indices=True)
        nearest=rgb[tuple(idx)]
        fill=np.asarray(PILImage.fromarray(nearest).filter(ImageFilter.GaussianBlur(5)))
    out=rgb.copy(); out[mask]=fill[mask]
    return out

def _cartoon_background(rgb,strength):
    # Light pencil wash, softly quantized colours, restrained outlines.
    im=PILImage.fromarray(rgb)
    smooth=np.asarray(im.filter(ImageFilter.MedianFilter(3)).filter(ImageFilter.GaussianBlur(.85)),dtype=np.float32)
    quant=np.round(smooth/20)*20
    gray=smooth.mean(axis=2)
    edge=np.hypot(ndi.sobel(gray,axis=0)/8,ndi.sobel(gray,axis=1)/8)
    weight=np.clip((edge-8)/50,0,.65)*(.30+.55*strength)
    wash=(.32*smooth+.68*quant)*.91+23
    return np.clip(wash*(1-weight[:,:,None]),0,255).astype(np.uint8)

class _Ink:
    """Supersampled transparent layer, coordinates remain in source pixels."""
    def __init__(self,w,h):
        self.size=(w,h); self.scale=2
        self.im=PILImage.new("RGBA",(w*2,h*2)); self.d=ImageDraw.Draw(self.im)
    def p(self,pt): return tuple(np.rint(np.asarray(pt)*self.scale).astype(int))
    def line(self,pts,fill,width):
        self.d.line([self.p(p) for p in pts],fill=fill,width=max(1,round(width*self.scale)),joint="curve")
    def polygon(self,pts,fill,outline=None,width=1):
        pp=[self.p(p) for p in pts]; self.d.polygon(pp,fill=fill)
        if outline is not None: self.line(list(pts)+[pts[0]],outline,width)
    def oval(self,c,rx,ry,fill,outline=None,width=1):
        rx,ry=max(.65,float(rx)),max(.65,float(ry))
        lo=self.p(np.asarray(c)-[rx,ry]); hi=self.p(np.asarray(c)+[rx,ry])
        self.d.ellipse((*lo,*hi),fill=fill,outline=outline,width=max(1,round(width*self.scale)))
    def finish(self):
        return np.asarray(self.im.resize(self.size,_RESAMPLE.LANCZOS))

def _over(canvas,layer,allowed=None):
    alpha=layer[...,3].astype(np.float32)/255
    if allowed is not None: alpha*=allowed
    alpha=alpha[:,:,None]
    return np.rint(canvas*(1-alpha)+layer[...,:3]*alpha).clip(0,255).astype(np.uint8)

def _draw_character(canvas,a,b,palette,person,head_size,gain,line_width,slimness,gesture_gain,protect):
    h,w=canvas.shape[:2]
    ink=(37,31,27); skin=_color(palette['skin']); shirt=_color(palette['shirt'])
    pants=_color(palette['pants']); shoe=_color(palette['shoe'])
    lw=max(1,float(line_width))
    body=_Ink(w,h); head=_Ink(w,h)
    if a is not None:
        sh=(a[11,:2]+a[12,:2])/2; hp=(a[23,:2]+a[24,:2])/2
        sw=float(np.clip(np.linalg.norm(a[11,:2]-a[12,:2]),10,min(w,h)*.75))
        axis=_unit(hp-sh) if _visible(a,23,24) else np.array([0.,1.])
        if not np.linalg.norm(axis): axis=np.array([0.,1.])
        across=np.array([axis[1],-axis[0]])
        torso_w=sw*(.24+.36*(1-slimness))
        hip_center=hp if _visible(a,23,24) else sh+axis*sw*.85
        # Thin silhouette, separate t-shirt, narrow trousers, sleeves and hands.
        root_sh=[sh-across*torso_w/2,sh+across*torso_w/2]
        root_hp=[hip_center-across*torso_w*.34,hip_center+across*torso_w*.34]
        if np.linalg.norm(root_sh[0]-a[11,:2])>np.linalg.norm(root_sh[1]-a[11,:2]):
            root_sh=root_sh[::-1]; root_hp=root_hp[::-1]
        def limb(pts,col,width):
            body.line(pts,ink,width+2*lw)
            body.line(pts,col,width)
            for p in (pts[0],pts[-1]): body.oval(p,width/2,width/2,col)
        for j,(u,v,t) in enumerate(((23,25,27),(24,26,28))):
            if _visible(a,u,v):
                pts=[root_hp[j],a[v,:2]]
                if _visible(a,t): pts.append(a[t,:2])
                limb(pts,pants,max(2,sw*(.075+.065*(1-slimness))))
                if _visible(a,t,31 if j==0 else 32):
                    foot=a[31 if j==0 else 32,:2]; c=(foot+a[t,:2])/2
                    body.oval(c,max(3,sw*.10),max(2,sw*.045),shoe,ink,lw)
        if _visible(a,11,12):
            body.polygon([root_sh[0],root_sh[1],root_hp[1],root_hp[0]],shirt,ink,lw)
            body.line([sh-across*torso_w*.18,sh+axis*sw*.055,sh+across*torso_w*.18],ink,lw*.75)
        for j,(u,v,t) in enumerate(((11,13,15),(12,14,16))):
            if _visible(a,u,v):
                elbow=a[v,:2]; pts=[root_sh[j],elbow]
                if _visible(a,t): pts.append(elbow+(a[t,:2]-elbow)*gesture_gain)
                width=max(1.4,sw*(.035+.045*(1-slimness)))
                limb(pts,skin,width)
                sleeve=root_sh[j]+(elbow-root_sh[j])*.20
                limb([root_sh[j],sleeve],shirt,width*1.45)
                if len(pts)==3:
                    palm=pts[-1]; r=max(2.8,width*1.05)
                    body.oval(palm,r,r*1.1,skin,ink,lw*.8)
                    body.line([palm+[-r*.45,-r*.1],palm+[r*.4,r*.3]],ink,max(.7,lw*.55))
        # Respect visible silhouette and foreground objects. A small allowance
        # surrounds the silhouette to avoid clipping narrow ink outlines.
        allowed=ndi.binary_dilation(person,iterations=max(2,int(lw+2))) & ~protect
        canvas=_over(canvas,body.finish(),allowed)
    else:
        sw=20.0
    if b is None and not _visible(a,0): return canvas
    if b is not None:
        c=(b[10]+b[152])/2
        xaxis=_unit(b[263]-b[33]); xaxis=xaxis if xaxis[0]>0 else -xaxis
        if not np.linalg.norm(xaxis): xaxis=np.array([1.,0.])
        yaxis=np.array([-xaxis[1],xaxis[0]])
        face_w=max(10,float(np.linalg.norm(b[234]-b[454])))
        face_h=max(10,float(np.linalg.norm(b[10]-b[152])))
        rx=float(np.clip(face_w*.56*head_size,8,min(w,h)*.33))
        ry=float(np.clip(face_h*.53*head_size,9,min(w,h)*.36))
        mouthgap=float(np.linalg.norm(b[13]-b[14])/face_w)
    else:
        c=a[0,:2]-np.array([0.,sw*.07]); xaxis=np.array([1.,0.]); yaxis=np.array([0.,1.])
        rx=float(np.clip(sw*.35*head_size,8,min(w,h)*.33)); ry=rx*1.08
        face_w=rx*2; face_h=ry*2; mouthgap=0
    ry*=1+min(.18,mouthgap*gain*.4)
    def f(x,y): return c+xaxis*x*rx+yaxis*y*ry
    def path(coords): return [f(x,y) for x,y in coords]
    # Ears, expressive shaped face, gentle pencil shadow, cap approximation.
    for side in (-1,1):
        head.oval(f(side*.98,.08),rx*.16,ry*.23,skin,ink,lw)
        head.line(path([(side*1.01,-.01),(side*1.06,.11),(side*1.01,.16)]),ink,lw*.65)
    theta=np.linspace(0,2*np.pi,64,endpoint=False)
    outline=[f(np.cos(t)*(1-.11*max(0,np.sin(t))),np.sin(t)) for t in theta]
    if a is not None and _visible(a,11,12):
        bottom=f(0,.80); sh=(a[11,:2]+a[12,:2])/2
        head.line([bottom,sh],ink,max(2,rx*.19)+lw*2)
        head.line([bottom,sh],skin,max(2,rx*.19))
    head.polygon(outline,skin,ink,lw)
    shadow=_color(np.asarray(skin)*.88)
    head.line(path([(-.83,.43),(-.65,.69),(-.35,.84),(.02,.91)]),shadow,max(1,lw*1.25))
    if palette.get('hair') is not None:
        hair=_color(palette['hair'])
        cap=[f(np.cos(t),np.sin(t)) for t in np.linspace(np.pi,2*np.pi,32)]
        cap+=path([(.83,-.22),(.37,-.34),(.08,-.23),(-.30,-.42),(-.65,-.24),(-.93,-.13)])
        head.polygon(cap,hair,ink,lw)
        for x in np.linspace(-.6,.6,5):
            head.line(path([(x-.12,-.73),(x+.14,-.38)]),_color(np.asarray(hair)*.83),max(.7,lw*.55))
    eyes=[(-1,(33,133,159,145,70,105,107,468)),(1,(362,263,386,374,336,334,300,473))]
    for side,(p,q,top,bot,bo,bm,bi,iris) in eyes:
        ex=side*.39; ey=-.12; opening=.22; tilt=0.; brow_lift=0.; px=0.; eye_w=.245
        if b is not None:
            eye_center=(b[p]+b[q])/2
            ex=float(np.clip(np.dot(eye_center-c,xaxis)/face_w*1.8,-.62,.62))
            ey=float(np.clip(np.dot(eye_center-c,yaxis)/face_h*1.65,-.32,.15))
            ew=max(2,float(np.linalg.norm(b[p]-b[q])))
            gap=float(np.linalg.norm(b[top]-b[bot])/ew)
            opening=float(np.clip(gap*(.75+.32*gain),.018,.48))
            eye_w=float(np.clip(ew/face_w*.95,.15,.30))
            tilt=float(np.clip(np.dot(b[bi]-b[bo],yaxis)/ew,-.45,.45))
            brow_lift=float(np.clip(np.dot(b[bm]-eye_center,-yaxis)/ew,.12,.65))
            if len(b)>iris: px=float(np.clip(np.dot(b[iris]-eye_center,xaxis)/ew,-.25,.25))
        center=f(ex,ey)
        if opening<.055:
            head.line(path([(ex-eye_w,ey),(ex,ey+.025),(ex+eye_w,ey)]),ink,lw)
        else:
            head.oval(center,rx*eye_w,ry*opening,(252,246,232),ink,lw*.85)
            pupil=f(ex+px*eye_w*1.3,ey+.015)
            pr=min(rx*eye_w*.46,ry*opening*.68)
            head.oval(pupil,pr,pr,ink)
            head.oval(pupil+[-pr*.24,-pr*.28],max(.7,pr*.25),max(.7,pr*.25),(255,251,240))
        by=ey-opening-.12-brow_lift*.11
        head.line(path([(ex-eye_w,by-tilt*.23),(ex,by-.04),(ex+eye_w,by+tilt*.23)]),ink,max(1,lw*1.3))
    # A small nose follows lateral nose position, rather than a generic dot.
    nx=float(np.clip(np.dot(b[1]-c,xaxis)/face_w*1.7,-.22,.22)) if b is not None else 0.
    head.line(path([(nx-.02,.12),(nx-.10,.29),(nx+.06,.31)]),ink,max(1,lw*.8))
    mouth_w=.25; mouth_y=.52; smile=0.
    if b is not None:
        mouth_w=float(np.clip(np.linalg.norm(b[61]-b[291])/face_w*.82,.17,.42))
        mouth_y=float(np.clip(np.dot((b[13]+b[14])/2-c,yaxis)/face_h*1.65,.33,.67))
        smile=float(np.clip(np.dot((b[13]+b[14]-b[61]-b[291])/2,yaxis)/face_h*gain*2,-.20,.20))
    opening=float(np.clip(mouthgap*gain,.0,.34))
    if opening>.045:
        head.oval(f(nx*.55,mouth_y),rx*mouth_w,ry*opening,ink)
        if opening>.11:
            head.line(path([(nx*.55-mouth_w*.65,mouth_y-opening*.52),(nx*.55+mouth_w*.65,mouth_y-opening*.52)]),(252,245,224),max(1,ry*opening*.28))
    else:
        head.line(path([(nx*.55+t*mouth_w,mouth_y+smile*(1-t*t)) for t in np.linspace(-1,1,16)]),ink,lw)
    if opening>.23:
        for side in (-1,1):
            head.line(path([(side*1.13,-.37),(side*1.30,-.53)]),ink,max(1,lw*.65))
    # Enlarged heads can extend beyond the original silhouette, but never
    # overwrite a manually protected foreground matte.
    return _over(canvas,head.finish(),~protect)

def _compose_frame(rgb,people,head_size,gain,line_width,slimness,gesture_gain,
                   mask_padding,background_strength,paper_texture,pencil_shading,
                   grain,hatch,plate=None,protect=None,extra=None,background_mode="Cartoon scene",table_top_percent=74):
    h,w=rgb.shape[:2]
    if protect is None: protect=np.zeros((h,w),bool)
    union=np.zeros((h,w),bool)
    for p in people: union|=p['mask']
    if extra is not None: union|=extra
    if mask_padding>0 and union.any():
        union=ndi.binary_dilation(union,iterations=mask_padding)
    union&=~protect
    white_mode=background_mode in ("White","White + simple table")
    if white_mode:
        # Start from an entirely new canvas; never composite any photographic
        # pixels, including missed detections and original furniture.
        canvas=np.full((h,w,3),255,np.uint8)
        # Visibility of tracked joints controls the cartoon, rather than
        # clipping ink back to the original human silhouette.
        draw_protect=np.zeros((h,w),bool)
        full_mask=np.ones((h,w),bool)
        if background_mode=="White + simple table":
            y=int(np.clip(h*table_top_percent/100,1,h-1))
            draw_protect[y:]=True
            canvas[y:]=[248,246,242]
            canvas[y:min(h,y+max(1,round(line_width)))]=[150,140,127]
    elif background_mode=="Cartoon scene":
        clean=_fill_background(rgb,union,plate)
        canvas=_cartoon_background(clean,background_strength)
        draw_protect=protect
    else:
        raise ValueError("Unknown background mode: "+str(background_mode))
    # Paint nearer/larger figures last. Figure size is a depth heuristic.
    for p in sorted(people,key=lambda p: (p['b'] is not None and np.linalg.norm(p['b'][10]-p['b'][152])) or (np.linalg.norm(p['a'][11,:2]-p['a'][12,:2]) if p['a'] is not None else 0)):
        draw_mask=full_mask if white_mode else p['mask']
        canvas=_draw_character(canvas,p['a'],p['b'],p['palette'],draw_mask,head_size,gain,line_width,slimness,gesture_gain,draw_protect)
    # Texture must not dirty the blank white canvas or the optional plain table.
    tex=grain*paper_texture-hatch*pencil_shading*(1-canvas.mean(axis=2)/255)
    if white_mode:
        tex*=np.any(canvas<255,axis=2)&~draw_protect
    return np.clip(canvas.astype(np.float32)+tex[:,:,None],0,255).astype(np.uint8),union

class PencilCartoonRendererV31:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "images":("IMAGE",),
            "max_characters":("INT",{"default":5,"min":1,"max":10}),
            "head_size":("FLOAT",{"default":1.65,"min":.8,"max":2.2,"step":.05}),
            "expression_gain":("FLOAT",{"default":2.8,"min":.5,"max":4.0,"step":.1}),
            "line_width":("INT",{"default":2,"min":1,"max":6}),
            "smoothing":("FLOAT",{"default":.4,"min":0.,"max":.9,"step":.05}),
            "slimness":("FLOAT",{"default":.85,"min":0.,"max":1.,"step":.05}),
            "gesture_gain":("FLOAT",{"default":1.1,"min":1.,"max":1.5,"step":.05}),
            "mask_threshold":("FLOAT",{"default":.35,"min":.10,"max":.85,"step":.05}),
            "mask_padding":("INT",{"default":5,"min":0,"max":24}),
            "background_strength":("FLOAT",{"default":.65,"min":0.,"max":1.,"step":.05}),
            "paper_texture":("FLOAT",{"default":.20,"min":0.,"max":1.,"step":.05}),
            "pencil_shading":("FLOAT",{"default":.25,"min":0.,"max":1.,"step":.05})},
            "optional":{"clean_background":("IMAGE",),"protect_foreground":("MASK",),"extra_person_mask":("MASK",)}}
    RETURN_TYPES=("IMAGE",)
    FUNCTION="render"
    CATEGORY="animation/stick figure"
    def render(self,images,max_characters,head_size,expression_gain,line_width,smoothing,
               slimness,gesture_gain,mask_threshold,mask_padding,background_strength,
               paper_texture,pencil_shading,clean_background=None,protect_foreground=None,extra_person_mask=None,background_mode="Cartoon scene",table_top_percent=74,v5_options=None):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions
        from scipy.optimize import linear_sum_assignment
        from pathlib import Path
        folder=Path(__file__).resolve().parent
        pose_model=folder/"pose_landmarker_lite.task"
        face_model=folder/"face_landmarker.task"
        if not pose_model.is_file():
            raise RuntimeError("V3.1: pose_landmarker_lite.task is missing next to __init__.py. Keep the existing V3 model.")
        n,h,w,c=images.shape
        if not n or c<3: raise ValueError("V3.1 expects an RGB IMAGE batch")
        ow,oh=_v5_size(w,h,v5_options['output_resolution']) if v5_options is not None else (w,h)
        if v5_options is not None:
            print(f"[Cartoon V5] Tracking {w}x{h}, drawing {ow}x{oh}, output batch approx. {n*ow*oh*12/1e9:.2f} GB RAM")
        output=torch.empty((n,oh,ow,3),dtype=torch.float32,device="cpu")
        def tensor_frame(t,i):
            return t[min(i,len(t)-1)].detach().cpu().numpy()
        rng=np.random.default_rng(42)
        grain=rng.normal(0,6,(h,w)).astype(np.float32)
        yy,xx=np.indices((h,w)); hatch=((xx+2*yy)%7==0).astype(np.float32)*13
        tracks={}; next_id=0; missed=0; fallback=0
        previous_scene=None; held=0
        def anchor(p):
            if p['a'] is not None and _visible(p['a'],11,12): return (p['a'][11,:2]+p['a'][12,:2])/2
            if p['b'] is not None: return p['b'][1]
            return p['a'][0,:2]
        with ExitStack() as stack:
            options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(pose_model)),
                running_mode=vision.RunningMode.IMAGE,num_poses=max_characters,
                min_pose_detection_confidence=.4,min_pose_presence_confidence=.4,output_segmentation_masks=True)
            pose=stack.enter_context(vision.PoseLandmarker.create_from_options(options))
            face=None
            try:
                fopts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(face_model)),
                    running_mode=vision.RunningMode.IMAGE,num_faces=max_characters,
                    min_face_detection_confidence=.4,min_face_presence_confidence=.4)
                face=stack.enter_context(vision.FaceLandmarker.create_from_options(fopts))
            except Exception as exc:
                print("[Cartoon V3.1] Face model unavailable; body-only faces:",str(exc)[:250])
            try:
                from comfy.utils import ProgressBar
                progress=ProgressBar(n)
            except Exception: progress=None
            for i in range(n):
                rgb=_rgb8(tensor_frame(images,i)[...,:3])
                if v5_options is not None:
                    small=_resize(rgb,32,18).astype(np.float32)
                    # reset track/history on strongly changed frames; avoid ghost
                    # characters after a cut. Approximate, not a shot detector.
                    if previous_scene is not None and np.mean(np.abs(small-previous_scene))>55:
                        tracks.clear()
                    previous_scene=small
                mpim=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                result=pose.detect(mpim)
                people=[]
                masks=getattr(result,"segmentation_masks",None)
                for j,landmarks in enumerate(result.pose_landmarks[:max_characters]):
                    a=np.asarray([[v.x*w,v.y*h,v.visibility or 0.] for v in landmarks],dtype=np.float32)
                    if a.shape!=(33,3) or not np.isfinite(a).all(): continue
                    m=_mask_array(masks[j],h,w) if masks is not None and j<len(masks) else None
                    m=m>=mask_threshold if m is not None else None
                    people.append({'a':a,'b':None,'mask':m})
                faces=[]
                if face is not None:
                    try:
                        fr=face.detect(mpim)
                        for landmarks in fr.face_landmarks:
                            b=np.asarray([[v.x*w,v.y*h] for v in landmarks],dtype=np.float32)
                            if len(b)>=468 and np.isfinite(b).all(): faces.append(b)
                    except Exception as exc:
                        print("[Cartoon V3.1] Face detection failed; body-only fallback:",str(exc)[:250]); face=None
                taken=set()
                if people and faces:
                    cost=np.array([[np.linalg.norm(p['a'][0,:2]-b[1]) for b in faces] for p in people])
                    rows,cols=linear_sum_assignment(cost)
                    for row,col in zip(rows,cols):
                        a=people[row]['a']; b=faces[col]
                        gate=max(12,np.linalg.norm(a[11,:2]-a[12,:2])*.65,np.linalg.norm(b[10]-b[152])*.75)
                        if cost[row,col]<=gate:
                            people[row]['b']=b; taken.add(col)
                # Finer face crop for a visible pose missed by full-frame face detector.
                if face is not None:
                    for p in people:
                        a=p['a']
                        if p['b'] is not None or not _visible(a,0): continue
                        center=a[0,:2]; span=max(16,np.linalg.norm(a[7,:2]-a[8,:2])*1.7,np.linalg.norm(a[11,:2]-a[12,:2])*.55)
                        x0,y0=np.maximum(0,np.floor(center-span).astype(int))
                        x1,y1=np.minimum([w,h],np.ceil(center+span).astype(int))
                        if x1-x0<16 or y1-y0<16: continue
                        try:
                            crop=np.ascontiguousarray(rgb[y0:y1,x0:x1])
                            fr=face.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=crop))
                            candidates=[np.asarray([[v.x*(x1-x0)+x0,v.y*(y1-y0)+y0] for v in lm],np.float32) for lm in fr.face_landmarks if len(lm)>=468]
                            candidates=[b for b in candidates if np.isfinite(b).all()]
                            if candidates:
                                b=min(candidates,key=lambda b:np.linalg.norm(b[1]-center))
                                if np.linalg.norm(b[1]-center)<span*.60:p['b']=b
                        except Exception as exc:
                            print("[Cartoon V3.1] Face crop failed; continuing:",str(exc)[:250]); face=None; break
                # A close-up face may be visible although the body is out of frame.
                for j,b in enumerate(faces):
                    if len(people)>=max_characters: break
                    if j in taken or any(p['b'] is not None and np.linalg.norm(p['b'][1]-b[1])<max(9,np.linalg.norm(b[10]-b[152])*.45) for p in people):continue
                    people.append({'a':None,'b':b,'mask':None})
                ids=list(tracks); assignments={}
                if people and ids:
                    costs=np.array([[np.linalg.norm(anchor(tracks[k])-anchor(p)) for p in people] for k in ids])
                    rr,cc=linear_sum_assignment(costs)
                    for r,j in zip(rr,cc):
                        if costs[r,j]<.16*np.hypot(w,h): assignments[j]=ids[r]
                for k in ids:
                    tracks[k]['age']+=1
                    if tracks[k]['age']>5:del tracks[k]
                for j,p in enumerate(people):
                    k=assignments.get(j)
                    if k is None: k=next_id;next_id+=1
                    old=tracks.get(k)
                    # Use unsmoothed coordinates for the removal mask so the mask does not trail movement.
                    if p['mask'] is None or not p['mask'].any():
                        p['mask']=_fallback_mask(p['a'],p['b'],h,w);fallback+=1
                    # Include the head footprint only for a face-only detection; do
                    # not destroy valid table pixels with a skeletal hull.
                    p['palette']=(_v5_palette if v5_options is not None else _skin_and_clothes)(rgb,p['a'],p['b'],p['mask'],old['palette'] if old else None)
                    if v5_options is not None:
                        p['face_age']=0 if p['b'] is not None else (old.get('face_age',0)+1 if old else 1)
                        if p['b'] is None and old is not None and old['b'] is not None and p['face_age']<=int(v5_options['hold_missing_frames']) and _visible(p['a'],0) and _visible(old['a'],0):
                            # Move the last face with the current head, only for a short gap.
                            offset=p['a'][0,:2]-old['a'][0,:2]
                            if np.linalg.norm(offset)<.10*np.hypot(w,h):
                                p['b']=old['b']+offset
                    if old:
                        for key in ('a','b'):
                            a,b=p[key],old[key]
                            if a is not None and b is not None and a.shape==b.shape:
                                if key=='a': a[:,:2]=a[:,:2]*(1-smoothing)+b[:,:2]*smoothing
                                else:p[key]=a*(1-smoothing)+b*smoothing
                    tracks[k]={**p,'age':0}
                if not people: missed+=1
                if v5_options is not None and background_mode in ("White","White + simple table"):
                    # Short hold bridges one or two missed detection frames.
                    # Never display more than the chosen cap. Prioritize real detections.
                    max_hold=int(v5_options['hold_missing_frames'])
                    for k,t in sorted(tracks.items(), key=lambda item:item[1]['age']):
                        if len(people)>=max_characters: break
                        if not 0<t['age']<=max_hold:continue
                        if any(np.linalg.norm(anchor(t)-anchor(p))<max(12,.035*np.hypot(w,h)) for p in people):continue
                        people.append(t);held+=1
                plate=None; protect=None
                if clean_background is not None:
                    plate=_resize(_rgb8(tensor_frame(clean_background,i)[...,:3]),w,h)
                if protect_foreground is not None:
                    m=tensor_frame(protect_foreground,i) if len(protect_foreground.shape)==3 else protect_foreground.detach().cpu().numpy()
                    protect=_resize(np.asarray(m,dtype=np.float32).squeeze(),w,h)>.5
                extra=None
                if extra_person_mask is not None:
                    m=tensor_frame(extra_person_mask,i) if len(extra_person_mask.shape)==3 else extra_person_mask.detach().cpu().numpy()
                    extra=_resize(np.asarray(m,dtype=np.float32).squeeze(),w,h)>.5
                if v5_options is not None:
                    canvas=_v5_compose(rgb,people,ow,oh,head_size,expression_gain,line_width,slimness,gesture_gain,
                        mask_padding,background_strength,background_mode,table_top_percent,v5_options,plate,protect,extra)
                else:
                    canvas,_=_compose_frame(rgb,people,head_size,expression_gain,line_width,slimness,
                        gesture_gain,mask_padding,background_strength,paper_texture,pencil_shading,grain,hatch,plate,protect,extra,background_mode,table_top_percent)
                output[i]=torch.from_numpy(np.array(canvas,copy=True)).float().div_(255)
                if progress:progress.update(1)
        if v5_options is not None:
            print(f"[Cartoon V5] Rendered {n} frames; {missed} had no detected people; {fallback} person masks used fallback; {held} short tracking holds.")
        else:
            print(f"[Cartoon V3.1] Rendered {n} frames; {missed} had no detected people; {fallback} person masks used landmark fallback.")
        return (output,)

NODE_CLASS_MAPPINGS["PencilCartoonRendererV31"]=PencilCartoonRendererV31
NODE_DISPLAY_NAME_MAPPINGS["PencilCartoonRendererV31"]="V3.1 Slim Pencil Cartoon — Human Replacement"

class PencilCartoonRendererV32(PencilCartoonRendererV31):
    @classmethod
    def INPUT_TYPES(cls):
        spec=super().INPUT_TYPES()
        spec["required"]["background_mode"]=(["White","White + simple table","Cartoon scene"],{"default":"White"})
        spec["required"]["table_top_percent"]=("INT",{"default":74,"min":35,"max":95,"step":1})
        return spec

    def render(self,images,max_characters,head_size,expression_gain,line_width,smoothing,
               slimness,gesture_gain,mask_threshold,mask_padding,background_strength,
               paper_texture,pencil_shading,background_mode,table_top_percent,
               clean_background=None,protect_foreground=None,extra_person_mask=None):
        return super().render(images,max_characters,head_size,expression_gain,line_width,smoothing,
            slimness,gesture_gain,mask_threshold,mask_padding,background_strength,paper_texture,pencil_shading,
            clean_background=clean_background,protect_foreground=protect_foreground,
            extra_person_mask=extra_person_mask,background_mode=background_mode,table_top_percent=table_top_percent)

NODE_CLASS_MAPPINGS["PencilCartoonRendererV32"]=PencilCartoonRendererV32
NODE_DISPLAY_NAME_MAPPINGS["PencilCartoonRendererV32"]="V3.2 Slim Pencil Cartoon — White Background"

# ---------------- V5 clean vector cartoon ----------------
# Same trackers; draw new high-resolution vector shapes, not enlarged video pixels.
def _v5_size(w,h,mode):
    if mode=="Input resolution": return max(2,2*round(w/2)),max(2,2*round(h/2))
    short={"480p":480,"720p":720,"1080p":1080}[mode]
    scale=min(short/min(w,h),3840/max(w,h))
    return max(2,2*round(w*scale/2)),max(2,2*round(h*scale/2))

def _mix(c,d,t):
    return _color(np.asarray(c,dtype=float)*(1-float(np.clip(t,0,1)))+np.asarray(d,dtype=float)*float(np.clip(t,0,1)))

def _curve(a,b,c,d=None,n=18):
    a,b,c=np.asarray(a),np.asarray(b),np.asarray(c)
    t=np.linspace(0,1,n)[:,None]
    if d is None:return (1-t)**2*a+2*(1-t)*t*b+t*t*c
    d=np.asarray(d)
    return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d

def _v5_palette(rgb,a,b,person,previous):
    # Color samples are visual approximations, not identity/ethnicity classification.
    out=_skin_and_clothes(rgb,a,b,person,previous)
    if b is None:
        out['hair']=previous.get('hair') if previous else None
        out['hair_confidence']=previous.get('hair_confidence',0.) if previous else 0.
        out['iris']=previous.get('iris') if previous else None
        return out
    # Prefer a group of cheek samples, not the upper forehead or lips.
    pts=[b[k] for k in (50,101,205,280,330,425,117,346)]
    samples=[_tone(rgb,[p],2,person) for p in pts]
    samples=[s for s in samples if s is not None]
    if len(samples)>=3:
        s=np.asarray(samples)
        # Reject unusually bright/dark outliers caused by glasses, catchlights or shadows.
        lum=s@np.array([.2126,.7152,.0722])
        order=np.argsort(lum); trim=order[1:-1] if len(s)>=5 else order
        skin=np.median(s[trim],axis=0)
        old=previous.get('skin') if previous else None
        out['skin']=skin if old is None else .86*old+.14*skin
    up=_unit(b[10]-b[152]); side=_unit(b[263]-b[33])
    height=max(8,np.linalg.norm(b[10]-b[152]))
    candidates=[]
    for t in (.055,.13,.20):
        for x in (-.19,0,.19):
            v=_tone(rgb,[b[10]+up*(t*height)+side*(x*height)],2,person)
            if v is not None:candidates.append(v)
    if candidates:
        arr=np.asarray(candidates)
        # Very similar forehead colours are not interpreted as hair.
        delta=np.linalg.norm(arr-out['skin'],axis=1)
        good=arr[delta>42]
        hair=np.median(good,axis=0) if len(good)>=max(3,int(len(arr)*.55)) else None
        old=previous.get('hair') if previous else None
        # Retain a reliable prior hair sample through a few ambiguous frames.
        # A short hysteresis avoids flickering caps when the person turns.
        confidence=previous.get('hair_confidence',0.) if previous else 0.
        confidence=min(1.,confidence+.34) if hair is not None else max(0.,confidence-.22)
        if hair is not None and old is not None: hair=.88*old+.12*hair
        if hair is None and confidence>.18:hair=old
        out['hair']=hair
        out['hair_confidence']=confidence
    else:
        out['hair']=previous.get('hair') if previous else None
        out['hair_confidence']=previous.get('hair_confidence',0.) if previous else 0.
    # Sample an iris colour conservatively when the landmark really exists.
    iris=_tone(rgb,[b[468],b[473]],1,person) if len(b)>=478 else None
    if iris is not None and np.linalg.norm(iris-out['skin'])>30:
        out['iris']=iris*.65
    else:out['iris']=previous.get('iris') if previous else None
    return out

class _V5Ink:
    def __init__(self,im,aa):
        self.im=im;self.d=ImageDraw.Draw(im);self.aa=aa
    def p(self,v):return tuple(np.rint(np.asarray(v)*self.aa).astype(int))
    def line(self,pts,col,width,round_caps=True):
        pts=[np.asarray(p,dtype=float) for p in pts]
        if len(pts)<2:return
        wi=max(1,int(round(width*self.aa)))
        self.d.line([self.p(p) for p in pts],fill=col,width=wi,joint="curve")
        if round_caps:
            r=width/2
            for pt in (pts[0],pts[-1]):
                self.d.ellipse((*self.p(pt-r),*self.p(pt+r)),fill=col)
    def poly(self,pts,fill,ink=None,width=1):
        pts=[np.asarray(p,dtype=float) for p in pts]
        self.d.polygon([self.p(p) for p in pts],fill=fill)
        if ink is not None:self.line(pts+[pts[0]],ink,width,False)
    def oval(self,c,rx,ry,fill,ink=None,width=1,side=None,down=None):
        c=np.asarray(c,dtype=float);side=np.array([1.,0.]) if side is None else side;down=np.array([0.,1.]) if down is None else down
        t=np.linspace(0,2*np.pi,64,endpoint=False)
        pts=[c+side*max(.5,rx)*np.cos(x)+down*max(.5,ry)*np.sin(x) for x in t]
        self.poly(pts,fill,ink,width)
    def stroke_limb(self,pts,fill,ink,width,lw):
        self.line(pts,ink,width+2*lw)
        self.line(pts,fill,width)

def _v5_draw_body(d,a,palette,lw,slimness,gesture_gain,shading):
    if a is None or not _visible(a,11,12):return
    ink=(35,32,31); skin=_color(palette['skin']);shirt=_color(palette['shirt'])
    pants=_color(palette['pants']);shoe=_color(palette['shoe'])
    sh=(a[11,:2]+a[12,:2])/2; hp=(a[23,:2]+a[24,:2])/2
    sw=max(lw*5,float(np.linalg.norm(a[11,:2]-a[12,:2])))
    # Ignore implausible projections of occluded hips.
    axis=_unit(hp-sh) if _visible(a,23,24) else np.array([0.,1.])
    if not np.linalg.norm(axis):axis=np.array([0.,1.])
    across=np.array([axis[1],-axis[0]])
    waist=hp if _visible(a,23,24) else sh+axis*sw*.9
    length=float(np.clip(np.linalg.norm(waist-sh),sw*.35,sw*2.2));waist=sh+axis*length
    tw=sw*(.35+.38*(1-slimness))
    if np.dot(a[11,:2]-sh,across)<0: signs=[-1,1]
    else: signs=[1,-1]
    roots=[sh+across*sign*tw*.5 for sign in signs]
    hips=[waist+across*sign*tw*.30 for sign in signs]
    leg_width=max(lw*.85,sw*(.075+.055*(1-slimness)))
    for j,(u,v,t,foot) in enumerate(((23,25,27,31),(24,26,28,32))):
        if not _visible(a,u,v):continue
        pts=[hips[j],a[v,:2]]
        if _visible(a,t):pts.append(a[t,:2])
        d.stroke_limb(pts,pants,ink,leg_width,lw*.75)
        if _visible(a,t,foot):
            ankle=a[t,:2]; toe=a[foot,:2]; dir=_unit(toe-ankle)
            if not np.linalg.norm(dir):dir=across*signs[j]
            normal=np.array([-dir[1],dir[0]])
            c=ankle+dir*sw*.065; rx=max(sw*.09,lw*2.5);ry=max(sw*.045,lw*1.4)
            d.oval(c,rx,ry,shoe,ink,lw*.75,dir,normal)
            d.line([c+dir*rx*-.65+normal*ry*.5,c+dir*rx*.65+normal*ry*.5],_mix(shoe,(255,255,255),.55),lw*.65)
            for q in (-.25,.1):
                d.line([c+dir*rx*q-normal*ry*.55,c+dir*rx*(q+.12)+normal*ry*.1],_mix(shoe,(255,255,255),.62),lw*.45)
    # Far arm and near arm are painted before shirt, making the sleeve join clean.
    for j,(u,v,t,pinky,index,thumb) in enumerate(((11,13,15,17,19,21),(12,14,16,18,20,22))):
        if not _visible(a,u,v):continue
        elbow=a[v,:2]; root=roots[j];pts=[root,elbow]
        if _visible(a,t):pts.append(elbow+(a[t,:2]-elbow)*gesture_gain)
        width=max(lw*.75,sw*(.04+.035*(1-slimness)))
        d.stroke_limb(pts,skin,ink,width,lw*.78)
        sleeve=root+(elbow-root)*.21
        d.stroke_limb([root,sleeve],shirt,ink,width*1.85,lw*.7)
        # Short sleeve seam.
        q=_unit(elbow-root);perp=np.array([-q[1],q[0]])
        d.line([sleeve-perp*width*.75,sleeve+perp*width*.75],_mix(shirt,ink,.27),lw*.55)
        if len(pts)==3:
            wrist=pts[-1]
            forward=_unit(wrist-elbow); observed=(a[index,:2]+a[pinky,:2])/2-a[t,:2] if _visible(a,index,pinky) else None
            if observed is not None and np.linalg.norm(observed)>lw*.4:
                forward=_unit(observed)
            if not np.linalg.norm(forward):forward=axis
            side=np.array([-forward[1],forward[0]])
            palm_size=max(width*1.18,lw*1.8)
            c=wrist+forward*palm_size*.46
            d.oval(c,palm_size*.92,palm_size*.65,skin,ink,lw*.75,forward,side)
            # Stylized thumb and two finger separations; no claim of finger tracking.
            thumb_sign=1.
            if _visible(a,thumb):thumb_sign=1 if np.dot(a[thumb,:2]-a[t,:2],side)>=0 else -1
            tc=c-forward*palm_size*.22+side*thumb_sign*palm_size*.56
            d.oval(tc,palm_size*.46,palm_size*.32,skin,ink,lw*.65,forward,side)
            for offset in (-.22,.12):
                base=c+side*palm_size*offset
                d.line([base+forward*palm_size*.39,base+forward*palm_size*.74],_mix(ink,skin,.28),lw*.40)
    # Rounded t-shirt silhouette, collar, hem and restrained folds.
    left=sh-across*tw*.51;right=sh+across*tw*.51;wr=waist+across*tw*.39;wl=waist-across*tw*.39
    pts=list(_curve(left,sh-axis*sw*.075,right))+list(_curve(right,right+axis*length*.38,wr))+list(_curve(wr,waist+axis*sw*.035,wl))+list(_curve(wl,left+axis*length*.45,left))
    d.poly(pts,shirt,ink,lw)
    if shading>0:
        d.poly([right-across*tw*.11,right+axis*length*.16,wr,wl+across*tw*.60,waist+across*tw*.20],_mix(shirt,ink,.20*shading))
    collar=list(_curve(sh-across*tw*.20,sh+axis*sw*.11,sh+across*tw*.20))
    d.line(collar,ink,lw*.75)
    d.line(list(_curve(wl+axis*-sw*.045,waist+axis*-sw*.02,wr+axis*-sw*.045)),_mix(shirt,ink,.36),lw*.58)
    if length>sw*.65:
        d.line(list(_curve(sh+axis*length*.7-across*tw*.29,sh+axis*length*.78-across*tw*.12,sh+axis*length*.88-across*tw*.26)),_mix(shirt,ink,.28),lw*.60)

def _v5_face_geometry(a,b,w,h,head_size,lw,gain):
    if b is None:
        if not _visible(a,0):return None
        sw=max(lw*5,np.linalg.norm(a[11,:2]-a[12,:2])) if a is not None else lw*10
        c=a[0,:2]-np.array([0.,sw*.075]);x=np.array([1.,0.]);y=np.array([0.,1.])
        rx=float(np.clip(sw*.34*head_size,lw*4,min(w,h)*.32));ry=rx*1.09
        return c,x,y,rx,ry,rx*2,ry*2,0.
    c=(b[10]+b[152])/2
    x=_unit(b[263]-b[33]); x=x if x[0]>=0 else -x
    if np.linalg.norm(x)<.5:x=np.array([1.,0.])
    y=np.array([-x[1],x[0]])
    fw=max(lw*4,float(np.linalg.norm(b[234]-b[454])))
    fh=max(lw*4,float(np.linalg.norm(b[10]-b[152])))
    rx=float(np.clip(fw*.56*head_size,lw*4,min(w,h)*.33))
    ry=float(np.clip(fh*.53*head_size,rx*.90,rx*1.30))
    mouth=float(np.clip(np.linalg.norm(b[13]-b[14])/fw,0,.3))
    ry*=1+min(.11,mouth*gain*.24)
    return c,x,y,rx,ry,fw,fh,mouth

def _v5_draw_head(d,a,b,palette,w,h,head_size,gain,lw,shading,eye_balance,hair_style):
    geom=_v5_face_geometry(a,b,w,h,head_size,lw,gain)
    if geom is None:return
    c,x,y,rx,ry,fw,fh,mouthgap=geom
    ink=(35,32,31);skin=_color(palette['skin'])
    shade=_mix(skin,ink,.20*shading);highlight=_mix(skin,(255,255,255),.18*shading)
    def f(u,v):return c+x*u*rx+y*v*ry
    def path(coords):return [f(u,v) for u,v in coords]
    def oval(u,v,ax,ay,fill,stroke=None,width=1):
        d.oval(f(u,v),rx*ax,ry*ay,fill,stroke,width,x,y)
    # Neck sits behind the head; ears share the person's skin colour.
    if a is not None and _visible(a,11,12):
        sh=(a[11,:2]+a[12,:2])/2
        if np.linalg.norm(sh-f(0,.76))<max(rx*2.3,ry*2.0):
            d.stroke_limb([f(0,.76),sh],skin,ink,max(lw*1.5,rx*.23),lw*.8)
    for side in (-1,1):
        oval(side*.955,.06,.16,.22,skin,ink,lw*.9)
        d.line(path([(side*1.01,-.015),(side*1.065,.045),(side*1.01,.125)]),_mix(ink,skin,.24),lw*.60)
    t=np.linspace(0,2*np.pi,96,endpoint=False)
    outline=[f(np.cos(q)*(1-.12*max(0,np.sin(q))),np.sin(q)) for q in t]
    d.poly(outline,skin,ink,lw)
    if shading:
        arc=[f(np.cos(q)*(1-.12*max(0,np.sin(q))),np.sin(q)) for q in np.linspace(.05,np.pi*.88,38)]
        inner=[f(np.cos(q)*.86*(1-.12*max(0,np.sin(q))),np.sin(q)*.87-.018) for q in np.linspace(np.pi*.88,.05,38)]
        d.poly(arc+inner,shade)
        d.line(path([(-.75,-.43),(-.61,-.61),(-.43,-.74)]),highlight,lw*.68)
        # restore outline after cel-shading
        d.line(outline+[outline[0]],ink,lw,False)
    # Hair occupies only the top quarter; never a broad mask across the eyes.
    hair=palette.get('hair')
    if hair_style!="None" and (hair is not None or hair_style!="Auto"):
        if hair is None:hair=(48,41,35)
        hair=_color(hair)
        arc=[f(np.cos(q)*1.015,np.sin(q)*1.035) for q in np.linspace(np.pi+0.36,2*np.pi-.36,45)]
        if hair_style=="Side-swept":
            lower=path([(.95,-.34),(.55,-.60),(.25,-.57),(-.04,-.35),(-.37,-.63),(-.70,-.47),(-.94,-.36)])
        else:
            lower=path([(.95,-.35),(.74,-.54),(.42,-.64),(0,-.65),(-.37,-.62),(-.72,-.52),(-.95,-.35)])
        d.poly(arc+lower,hair,ink,lw)
        if shading:
            d.line(list(_curve(f(-.62,-.75),f(-.32,-.97),f(.25,-.89))),_mix(hair,(255,255,255),.20*shading),max(lw*.6,rx*.017))
    # Eye landmarks inform openness, shape, gaze and brows; bound distortion,
    # blend the geometry of both open eyes but preserve genuine blinks/winks.
    specs=[]
    for side,ids in [(-1,(33,133,159,145,70,105,107,468)),(1,(362,263,386,374,336,334,300,473))]:
        ex=side*.36;ey=-.13; gap=.22; ew=.19; gaze=0.; brow=.24;tilt=0.
        if b is not None:
            p,q,u,l,o,m,inn,iris=ids
            ec=(b[p]+b[q])/2; wid=max(lw,float(np.linalg.norm(b[p]-b[q])))
            ex=.78*side*.36+.22*float(np.clip(np.dot(ec-c,x)/fw*1.75,-.52,.52))
            ey=.68*(-.13)+.32*float(np.clip(np.dot(ec-c,y)/fh*1.7,-.32,.14))
            gap=float(np.clip(np.linalg.norm(b[u]-b[l])/wid,0,.85))
            ew=float(np.clip(wid/fw*.87,.16,.235))
            brow=float(np.clip(np.dot(b[m]-ec,-y)/wid,.10,.75))
            tilt=float(np.clip(np.dot(b[inn]-b[o],y)/wid,-.4,.4))
            if len(b)>iris:gaze=float(np.clip(np.dot(b[iris]-ec,x)/wid,-.23,.23))
        specs.append([ex,ey,gap,ew,gaze,brow,tilt,side])
    avgw=np.mean([s[3] for s in specs]);avgg=np.mean([s[2] for s in specs])
    both_open=all(s[2]>.085 for s in specs)
    for ex,ey,gap,ew,gaze,brow,tilt,side in specs:
        ew=ew*(1-eye_balance)+avgw*eye_balance
        gap=(gap*(1-eye_balance)+avgg*eye_balance) if both_open else gap
        # Convert landmark aspect to restrained cartoon whites: bounded oval,
        # never giant narrow "pill" eyes.
        if gap<.07:
            d.line(list(_curve(f(ex-ew,ey),f(ex,ey+.045),f(ex+ew,ey))),ink,lw*.95)
            ah=.04
        else:
            ah=float(np.clip(.09+gap*(.19+.075*gain),.08,ew*rx/ry*1.32))
            oval(ex,ey,ew,ah,(255,254,250),ink,lw*.84)
            iriscolor=palette.get('iris')
            if iriscolor is None:iriscolor=(54,50,46)
            pr=max(.8,min(rx*ew*.48,ry*ah*.72))
            pup=f(ex+gaze*ew*1.05,ey+.015)
            d.oval(pup,pr,pr,_color(iriscolor),ink,lw*.38,x,y)
            d.oval(pup,pr*.68,pr*.68,(28,27,26),None,1,x,y)
            d.oval(pup-x*pr*.28-y*pr*.28,pr*.23,pr*.23,(255,255,255),None,1,x,y)
        by=float(np.clip(ey-ah-.09-brow*.10*gain,-.66,-.23))
        brow_pts=_curve(f(ex-ew*1.12,by-tilt*.12),f(ex,by-.075),f(ex+ew*1.10,by+tilt*.12))
        d.line(list(brow_pts),ink,lw*1.35)
    # Nose bridge follows the detected lateral nose position.
    nx=float(np.clip(np.dot(b[1]-c,x)/fw*1.45,-.18,.18)) if b is not None else 0.
    nose=_curve(f(nx+.015,.045),f(nx-.10,.17),f(nx-.12,.26),f(nx+.075,.265))
    d.line(list(nose),_mix(ink,skin,.12),lw*.8)
    # Curved mouth with distinct lip, dark interior, teeth and tongue.
    mw=.24;my=.51;smile=0.
    if b is not None:
        mw=float(np.clip(np.linalg.norm(b[61]-b[291])/fw*.78,.17,.37))
        my=float(np.clip(np.dot((b[13]+b[14])/2-c,y)/fh*1.60,.36,.61))
        smile=float(np.clip(np.dot((b[13]+b[14]-b[61]-b[291])/2,y)/fh*gain*2,-.16,.16))
    mo=float(np.clip(mouthgap*gain,0,.245))
    mx=nx*.5
    if mo>.035:
        top=list(_curve(f(mx-mw,my),f(mx-mw*.35,my-mo*.68-smile*.25),f(mx+mw*.35,my-mo*.68-smile*.25),f(mx+mw,my)))
        bottom=list(_curve(f(mx+mw,my),f(mx+mw*.64,my+mo*1.12),f(mx-mw*.64,my+mo*1.12),f(mx-mw,my)))
        d.poly(top+bottom,(47,31,33),ink,lw*.93)
        if mo>.10:
            # Inset teeth/tongue contours stay inside the animated mouth.
            d.poly(path([(mx-mw*.60,my-mo*.26),(mx+mw*.60,my-mo*.26),(mx+mw*.49,my+mo*.02),(mx-mw*.49,my+mo*.02)]),(255,249,234))
            d.poly(list(_curve(f(mx-mw*.42,my+mo*.37),f(mx,my+mo*.10),f(mx+mw*.42,my+mo*.37)))+list(_curve(f(mx+mw*.42,my+mo*.37),f(mx,my+mo*.66),f(mx-mw*.42,my+mo*.37))), (175,88,91))
    else:
        d.line(list(_curve(f(mx-mw,my),f(mx,my+smile),f(mx+mw,my))),ink,lw)
        if smile>.045:
            d.line(path([(mx-mw,my),(mx-mw-.025,my-.018)]),ink,lw*.7)

def _v5_compose(rgb,people,ow,oh,head_size,gain,line_width,slimness,gesture_gain,
                mask_padding,background_strength,background_mode,table_top_percent,
                options,plate=None,protect=None,extra=None):
    h,w=rgb.shape[:2];aa=int(options['antialias'])
    # Limit stroke scale relative to the shorter output dimension.
    lw=max(.7,line_width*min(ow,oh)/360)
    white=background_mode in ('White','White + simple table')
    if white:
        high=PILImage.new("RGB",(ow*aa,oh*aa),(255,255,255));d=_V5Ink(high,aa)
    else:
        union=np.zeros((h,w),bool)
        for p in people:union|=p['mask']
        if extra is not None:union|=extra
        if mask_padding and union.any():union=ndi.binary_dilation(union,iterations=mask_padding)
        if protect is not None:union&=~protect
        base=_cartoon_background(_fill_background(rgb,union,plate),background_strength)
        canvas=_resize(base,ow,oh).copy()
        pm=np.zeros((oh,ow),bool) if protect is None else _resize(protect.astype(np.uint8),ow,oh,True)>0
    scale=np.array([ow/w,oh/h],dtype=np.float32)
    for p in sorted(people,key=lambda p: float(np.linalg.norm(p['b'][10]-p['b'][152])) if p['b'] is not None else float(np.linalg.norm(p['a'][11,:2]-p['a'][12,:2])) if p['a'] is not None else 0.):
        a=p['a']; b=p['b']; pal=p['palette']
        if a is not None:a=a.copy();a[:,:2]*=scale
        if b is not None:b=b*scale
        if white:
            _v5_draw_body(d,a,pal,lw,slimness,gesture_gain,options['shading_strength'])
            _v5_draw_head(d,a,b,pal,ow,oh,head_size,gain,lw,options['shading_strength'],options['eye_balance'],options['hair_style'])
        else:
            layer=PILImage.new('RGBA',(ow*aa,oh*aa));ink=_V5Ink(layer,aa)
            _v5_draw_body(ink,a,pal,lw,slimness,gesture_gain,options['shading_strength'])
            allowed=ndi.binary_dilation(_resize(p['mask'].astype(np.uint8),ow,oh,True)>0,iterations=max(1,int(lw+2)))&~pm
            canvas=_over(canvas,np.asarray(layer.resize((ow,oh),_RESAMPLE.LANCZOS)),allowed)
            layer=PILImage.new('RGBA',(ow*aa,oh*aa));ink=_V5Ink(layer,aa)
            _v5_draw_head(ink,a,b,pal,ow,oh,head_size,gain,lw,options['shading_strength'],options['eye_balance'],options['hair_style'])
            canvas=_over(canvas,np.asarray(layer.resize((ow,oh),_RESAMPLE.LANCZOS)),~pm)
    if white:
        if background_mode=="White + simple table":
            # Generic foreground desk, not recovered source furniture.
            y=float(oh*table_top_percent/100)
            d.poly([(0,y),(ow,y),(ow,oh),(0,oh)],(250,248,244))
            d.line([(0,y),(ow,y)],(143,134,124),max(.8,lw*.55),False)
        canvas=np.asarray(high.resize((ow,oh),_RESAMPLE.LANCZOS))
    # Clean style has no random grain or texture. The result is not an upscale
    # of a small raster cartoon: geometry was drawn directly at the output size.
    return np.ascontiguousarray(canvas)

class CleanCartoonRendererV5(PencilCartoonRendererV32):
    @classmethod
    def INPUT_TYPES(cls):
        # Same geometry and tracking controls, but no pencil/noise widgets.
        spec=super().INPUT_TYPES()
        req=spec['required']
        del req['paper_texture'];del req['pencil_shading']
        req['head_size'][1]['default']=1.50
        req['expression_gain'][1]['default']=2.2
        req['slimness'][1]['default']=.82
        req['output_resolution']=(['480p','720p','1080p','Input resolution'],{'default':'720p'})
        req['antialias']=(['2x','3x','1x'],{'default':'2x'})
        req['shading_strength']=('FLOAT',{'default':.65,'min':0.,'max':1.,'step':.05})
        req['eye_balance']=('FLOAT',{'default':.75,'min':0.,'max':1.,'step':.05})
        req['hair_style']=(['Auto','Short','Side-swept','None'],{'default':'Auto'})
        req['hold_missing_frames']=('INT',{'default':2,'min':0,'max':5,'step':1})
        return spec
    def render(self,images,max_characters,head_size,expression_gain,line_width,smoothing,
               slimness,gesture_gain,mask_threshold,mask_padding,background_strength,
               background_mode,table_top_percent,output_resolution,antialias,shading_strength,
               eye_balance,hair_style,hold_missing_frames,clean_background=None,protect_foreground=None,extra_person_mask=None):
        return PencilCartoonRendererV31.render(self,images,max_characters,head_size,expression_gain,line_width,smoothing,
            slimness,gesture_gain,mask_threshold,mask_padding,background_strength,0.,0.,
            clean_background=clean_background,protect_foreground=protect_foreground,extra_person_mask=extra_person_mask,
            background_mode=background_mode,table_top_percent=table_top_percent,
            v5_options=dict(output_resolution=output_resolution,antialias=int(antialias[0]),
              shading_strength=shading_strength,eye_balance=eye_balance,hair_style=hair_style,
              hold_missing_frames=hold_missing_frames))

NODE_CLASS_MAPPINGS['CleanCartoonRendererV5']=CleanCartoonRendererV5
NODE_DISPLAY_NAME_MAPPINGS['CleanCartoonRendererV5']='V5 Clean Cartoon — HD Character Animation'
