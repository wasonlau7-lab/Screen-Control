let myHandLandmarker;
let myGestureRecognizer;
let myPoseLandmarker;
let myFaceLandmarker;
let handLandmarks;
let gestureResults;
let poseLandmarks;
let faceLandmarks;
let myCapture;
let lastVideoTime = -1;

let sceneBuffer;
let palmAngleTarget = 0;
let palmAngleSmoothed = 0;
let warpAmountTarget = 0;
let warpAmountSmoothed = 0;
let scaleTarget = 1;
let scaleSmoothed = 1;
let palmDetected = false;

const trackingConfig = {
  doAcquireHandLandmarks: !true,
  doAcquireHandGesture: true,
  doAcquirePoseLandmarks: !true,
  doAcquireFaceLandmarks: !true,
  doAcquireFaceMetrics: !true,
  poseModelLiteOrFull: "lite",
  cpuOrGpuString: "GPU",
  maxNumHands: 2,
  maxNumPoses: 1,
  maxNumFaces: 1,
};

async function preload() {
  const mediapipe_module = await import('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.js');
  
  HandLandmarker = mediapipe_module.HandLandmarker;
  GestureRecognizer = mediapipe_module.GestureRecognizer;
  PoseLandmarker = mediapipe_module.PoseLandmarker;
  FaceLandmarker = mediapipe_module.FaceLandmarker;
  FilesetResolver = mediapipe_module.FilesetResolver;
  
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
  );

  if (trackingConfig.doAcquireHandLandmarks){
    myHandLandmarker = await HandLandmarker.createFromOptions(vision, {
      numHands: trackingConfig.maxNumHands,
      runningMode: "VIDEO",
      baseOptions: {
        delegate: trackingConfig.cpuOrGpuString,
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      },
    });
  }

  if(trackingConfig.doAcquireHandGesture){
    myGestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
      baseOptions: {
        delegate: trackingConfig.cpuOrGpuString,
        modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
      },
      runningMode:  "VIDEO",
      numHands: trackingConfig.maxNumHands
    });
  }

  if (trackingConfig.doAcquirePoseLandmarks){
    const poseModelLite = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
    const poseModelFull = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task";
    let poseModel = poseModelLite;
    poseModel = (trackingConfig.poseModelLiteOrFull == "full") ? poseModelFull:poseModelLite;
    myPoseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      numPoses: trackingConfig.maxNumPoses,
      runningMode: "VIDEO",
      baseOptions: {
        modelAssetPath: poseModel,
        delegate:trackingConfig.cpuOrGpuString,
      },
    });
  }
  
  if (trackingConfig.doAcquireFaceLandmarks){
    myFaceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      numFaces: trackingConfig.maxNumFaces,
      runningMode: "VIDEO",
      outputFaceBlendshapes:trackingConfig.doAcquireFaceMetrics,
      baseOptions: {
        delegate: trackingConfig.cpuOrGpuString,
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      },
    });
  }
}

async function predictWebcam() {
  let startTimeMs = performance.now();
  if (lastVideoTime !== myCapture.elt.currentTime) {
    if (trackingConfig.doAcquireHandLandmarks && myHandLandmarker) {
      handLandmarks = myHandLandmarker.detectForVideo(myCapture.elt,startTimeMs);
    }
    if (trackingConfig.doAcquireHandGesture && myGestureRecognizer) {
      gestureResults = myGestureRecognizer.recognizeForVideo(myCapture.elt,startTimeMs);
    }
    if (trackingConfig.doAcquirePoseLandmarks && myPoseLandmarker) {
      poseLandmarks = myPoseLandmarker.detectForVideo(myCapture.elt,startTimeMs);
    }
    if (trackingConfig.doAcquireFaceLandmarks && myFaceLandmarker) {
      faceLandmarks = myFaceLandmarker.detectForVideo(myCapture.elt,startTimeMs);
    }
    lastVideoTime = myCapture.elt.currentTime;
  }
  window.requestAnimationFrame(predictWebcam);
}

function setup() {
  createCanvas(windowWidth, windowHeight);
  myCapture = createCapture(VIDEO);
  myCapture.size(320, 240);
  myCapture.hide();
  sceneBuffer = createGraphics(width, height);
  predictWebcam();
}

function draw() {
  background("white");
  analyzePalmControl();
  renderSceneToBuffer();
  drawWarpedScene();
  drawHandPoints();
  drawGestures();
  drawPosePoints(); 
  drawFacePoints();
  drawFaceMetrics();
  drawDiagnosticInfo();
  drawCircularMask();
}

function drawCircularMask() {
  push();

  let r = min(width, height) * 0.5;

  noStroke();
  fill(255);

  beginShape();
  vertex(0, 0);
  vertex(width, 0);
  vertex(width, height);
  vertex(0, height);

  beginContour();
  for (let a = TWO_PI; a >= 0; a -= 0.05) {
    let x = width / 2 + cos(a) * r;
    let y = height / 2 + sin(a) * r;
    vertex(x, y);
  }
  endContour();

  endShape(CLOSE);

  pop();
}

function analyzePalmControl() {
  palmDetected = false;

  let landmarks = getMainHandLandmarks();
  if (!landmarks) {
    palmAngleTarget = lerp(palmAngleTarget, 0, 0.08);
    warpAmountTarget = lerp(warpAmountTarget, 0, 0.08);
    scaleTarget = lerp(scaleTarget, 1.0, 0.08);

    palmAngleSmoothed = lerp(palmAngleSmoothed, palmAngleTarget, 0.15);
    warpAmountSmoothed = lerp(warpAmountSmoothed, warpAmountTarget, 0.15);
    scaleSmoothed = lerp(scaleSmoothed, scaleTarget, 0.15);
    return;
  }

  palmDetected = true;

  let wrist = landmarks[0];
  let indexMCP = landmarks[5];
  let middleMCP = landmarks[9];
  let pinkyMCP = landmarks[17];

  let wx = map(wrist.x, 0, 1, width, 0);
  let wy = map(wrist.y, 0, 1, 0, height);

  let mx = map(middleMCP.x, 0, 1, width, 0);
  let my = map(middleMCP.y, 0, 1, 0, height);

  let ix = map(indexMCP.x, 0, 1, width, 0);
  let iy = map(indexMCP.y, 0, 1, 0, height);

  let px = map(pinkyMCP.x, 0, 1, width, 0);
  let py = map(pinkyMCP.y, 0, 1, 0, height);

  let palmAngle = atan2(my - wy, mx - wx);
  palmAngle = palmAngle + HALF_PI;
  palmAngle = constrain(palmAngle, -PI / 2, PI / 2);

  let palmWidth = dist(ix, iy, px, py);

  let angleNorm = map(abs(palmAngle), 0, PI / 2, 0, 1);
  let warpStrength = angleNorm * 55.0;
  let scaleValue = 1.0 + angleNorm * 0.18;

  let sizeFactor = map(palmWidth, 40, 180, 0.3, 1.0);
  sizeFactor = constrain(sizeFactor, 0.3, 1.0);

  palmAngleTarget = palmAngle * 0.9;
  warpAmountTarget = warpStrength * sizeFactor;
  scaleTarget = 1.0 + (scaleValue - 1.0) * sizeFactor;

  palmAngleSmoothed = lerp(palmAngleSmoothed, palmAngleTarget, 0.18);
  warpAmountSmoothed = lerp(warpAmountSmoothed, warpAmountTarget, 0.18);
  scaleSmoothed = lerp(scaleSmoothed, scaleTarget, 0.18);
}

function getMainHandLandmarks() {
  if (trackingConfig.doAcquireHandGesture &&
      gestureResults &&
      gestureResults.landmarks &&
      gestureResults.landmarks.length > 0) {
    return gestureResults.landmarks[0];
  }

  if (trackingConfig.doAcquireHandLandmarks &&
      handLandmarks &&
      handLandmarks.landmarks &&
      handLandmarks.landmarks.length > 0) {
    return handLandmarks.landmarks[0];
  }

  return null;
}

function renderSceneToBuffer() {
  sceneBuffer.push();
  sceneBuffer.clear();
  sceneBuffer.background(255);

  myCapture.loadPixels();

  let step = 8;

  for (let y = 0; y < myCapture.height; y += step) {
    for (let x = 0; x < myCapture.width; x += step) {
      let index = (x + y * myCapture.width) * 4;

      let r = myCapture.pixels[index + 0];
      let g = myCapture.pixels[index + 1];
      let b = myCapture.pixels[index + 2];

      let brightnessValue = (r + g + b) / 3;

      let bw = brightnessValue > 120 ? 255 : 0;

      let drawX = map(x, 0, myCapture.width, width, 0);
      let drawY = map(y, 0, myCapture.height, 0, height);
      let drawW = width / myCapture.width * step;
      let drawH = height / myCapture.height * step;

      sceneBuffer.noStroke();
      sceneBuffer.fill(bw);
      sceneBuffer.rect(drawX, drawY, drawW, drawH);
    }
  }

  sceneBuffer.pop();
}

function drawWarpedScene() {
  push();
  translate(width / 2, height / 2);
  rotate(palmAngleSmoothed);
  scale(scaleSmoothed);

  imageMode(CENTER);

  let strips = 70;
  let stripH = height / strips;

  for (let i = 0; i < strips; i++) {
    let sy = i * stripH;
    let yCenter = sy - height / 2 + stripH / 2;

    let offsetX = sin(i * 0.35 + frameCount * 0.08) * warpAmountSmoothed;
    let localW = width + abs(offsetX) * 0.35;

    image(
      sceneBuffer,
      offsetX,
      yCenter,
      localW,
      stripH + 1,
      0,
      sy,
      width,
      stripH + 1
    );
  }

  pop();
}

function drawVideoBackground() {
  push();
  translate(width, 0);
  scale(-1, 1);
  tint(255, 255, 255, 72);
  image(myCapture, 0, 0, width, height);
  tint(255);
  pop();
}

function drawHandPoints() {
  if (trackingConfig.doAcquireHandLandmarks) {
    if (handLandmarks && handLandmarks.landmarks) {
      drawHandLandMarks(handLandmarks.landmarks);
    }
  }
}

function drawHandLandMarks(landmarks) {
  const nHands = landmarks.length;
  if (nHands > 0) {
    noFill();
    stroke("black");
    
    strokeWeight(2.0);
    for (let h = 0; h < nHands; h++) {
      let joints = landmarks[h];
      drawConnectors(joints, HANDLANDMARKER_PALM);
      drawConnectors(joints, HANDLANDMARKER_THUMB);
      drawConnectors(joints, HANDLANDMARKER_INDEX_FINGER);
      drawConnectors(joints, HANDLANDMARKER_MIDDLE_FINGER);
      drawConnectors(joints, HANDLANDMARKER_RING_FINGER);
      drawConnectors(joints, HANDLANDMARKER_PINKY);
    }
    
    strokeWeight(1.0);
    stroke("black");
    fill("red");
    for (let h = 0; h < nHands; h++) {
      let joints = landmarks[h];
      for (let i = 0; i <= 20; i++) {
        let px = joints[i].x;
        let py = joints[i].y;
        px = map(px, 0, 1, width, 0);
        py = map(py, 0, 1, 0, height);
        circle(px, py, 9);
      }
    }
  }
}

function drawGestures(){
  if (trackingConfig.doAcquireHandGesture) {
    if (gestureResults && gestureResults.landmarks) {
      drawHandLandMarks(gestureResults.landmarks);
    }

    if(gestureResults && gestureResults.gestures){
      for (let i = 0; i < gestureResults.gestures.length; i++) {
        noStroke();
        fill(255, 0, 0);
        textSize(20);
        let name = gestureResults.gestures[i][0].categoryName;
        let score = gestureResults.gestures[i][0].score;
        let right_or_left = gestureResults.handednesses[i][0].hand;
        
        let pos = {
          x: gestureResults.landmarks[i][0].x * width,
          y: gestureResults.landmarks[i][0].y * height,
        };
        textSize(48);
        fill(0);
        textAlign(CENTER, CENTER);
        let mapX = map(pos.x, 0, width, width, 0);
        text(name, mapX, pos.y);

        if (i === 0) {
          textSize(14);
          text("rotate: " + nf(degrees(palmAngleSmoothed), 1, 1) + " deg", mapX, pos.y - 38);
        }
      }
    }
  }
}

function drawPosePoints(){
  if (trackingConfig.doAcquirePoseLandmarks) {
    if (poseLandmarks && poseLandmarks.landmarks) {
      const nPoses = poseLandmarks.landmarks.length;
      if (nPoses > 0) {
        noFill();
        stroke("darkblue");
        strokeWeight(2.0);
        for (let h = 0; h < nPoses; h++) {
          let joints = poseLandmarks.landmarks[h];
          drawConnectors(joints, PoseLandmarker.POSE_CONNECTIONS);
        }
      }
    }
  }
}

function drawFacePoints() {
  if (trackingConfig.doAcquireFaceLandmarks) {
    if (faceLandmarks && faceLandmarks.faceLandmarks) {
      const nFaces = faceLandmarks.faceLandmarks.length;
      if (nFaces > 0) {
        for (let f = 0; f < nFaces; f++) {
          let aFace = faceLandmarks.faceLandmarks[f];
          if (aFace) {
            let nFaceLandmarks = aFace.length;
            
            noFill();
            stroke("black");
            strokeWeight(1.0);
            for (let i = 0; i < nFaceLandmarks; i++) {
              let px = aFace[i].x;
              let py = aFace[i].y;
              px = map(px, 0, 1, width, 0);
              py = map(py, 0, 1, 0, height);
              circle(px, py, 1);
            }
            
            noFill();
            stroke("black");
            strokeWeight(2.0);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYE);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_RIGHT_EYEBROW);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_LEFT_EYE);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_LEFT_EYEBROW);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_FACE_OVAL);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_LIPS);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS);
            drawConnectors(aFace, FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS);
            drawConnectors(aFace, FACELANDMARKER_NOSE);
          }
        }
      }
    }
  }
}

function drawFaceMetrics(){
  if (trackingConfig.doAcquireFaceLandmarks && 
      trackingConfig.doAcquireFaceMetrics){
    if (faceLandmarks && faceLandmarks.faceBlendshapes) {
      const nFaces = faceLandmarks.faceLandmarks.length;
      for (let f = 0; f < nFaces; f++) {
        let aFaceMetrics = faceLandmarks.faceBlendshapes[f];
        if (aFaceMetrics){
          
          fill('black'); 
          textSize(7); 
          let tx = 40; 
          let ty = 40; 
          let dy = 8.5;
          let vx0 = tx-5; 
          let vx1 = tx-35;
          
          let nMetrics = aFaceMetrics.categories.length; 
          for (let i=1; i<nMetrics; i++){
            let metricName = aFaceMetrics.categories[i].categoryName;
            noStroke();
            text(metricName, tx,ty); 
            
            let metricValue = aFaceMetrics.categories[i].score;
            let vx = map(metricValue,0,1,vx0,vx1);
            stroke(0,0,0); 
            strokeWeight(2.0); 
            line(vx0,ty-2, vx,ty-2); 
            stroke(0,0,0,20);
            line(vx0,ty-2, vx1,ty-2); 
            ty+=dy;
          }
        }
      }
    }
  }
}

function drawConnectors(landmarks, connectorSet) {
  if (landmarks) {
    let nConnectors = connectorSet.length;
    for (let i=0; i<nConnectors; i++){
      let index0 = connectorSet[i].start; 
      let index1 = connectorSet[i].end;
      let x0 = map(landmarks[index0].x, 0,1, width,0);
      let y0 = map(landmarks[index0].y, 0,1, 0,height);
      let x1 = map(landmarks[index1].x, 0,1, width,0);
      let y1 = map(landmarks[index1].y, 0,1, 0,height);
      line(x0,y0, x1,y1); 
    }
  }
}

function drawDiagnosticInfo() {
  noStroke();
  fill("black");
  textSize(12); 
  text("FPS: " + int(frameRate()), 40, 30);
  text("Palm detected: " + palmDetected, 40, 48);
  text("Rotation: " + nf(degrees(palmAngleSmoothed), 1, 1), 40, 66);
  text("Warp: " + nf(warpAmountSmoothed, 1, 1), 40, 84);
}