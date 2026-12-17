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
               paper_texture,pencil_shading,clean_background=None,protect_foreground=None,extra_person_mask=None,background_mode="Cartoon scene",table_top_percent=74):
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
        output=torch.empty((n,h,w,3),dtype=torch.float32,device="cpu")
        def tensor_frame(t,i):
            return t[min(i,len(t)-1)].detach().cpu().numpy()
        rng=np.random.default_rng(42)
        grain=rng.normal(0,6,(h,w)).astype(np.float32)
        yy,xx=np.indices((h,w)); hatch=((xx+2*yy)%7==0).astype(np.float32)*13
        tracks={}; next_id=0; missed=0; fallback=0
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
                    p['palette']=_skin_and_clothes(rgb,p['a'],p['b'],p['mask'],old['palette'] if old else None)
                    if old:
                        for key in ('a','b'):
                            a,b=p[key],old[key]
                            if a is not None and b is not None and a.shape==b.shape:
                                if key=='a': a[:,:2]=a[:,:2]*(1-smoothing)+b[:,:2]*smoothing
                                else:p[key]=a*(1-smoothing)+b*smoothing
                    tracks[k]={**p,'age':0}
                if not people: missed+=1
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
                canvas,_=_compose_frame(rgb,people,head_size,expression_gain,line_width,slimness,
                    gesture_gain,mask_padding,background_strength,paper_texture,pencil_shading,grain,hatch,plate,protect,extra,background_mode,table_top_percent)
                output[i]=torch.from_numpy(canvas).float().div_(255)
                if progress:progress.update(1)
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
