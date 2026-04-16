import React, { useState, useRef, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs-core';
import '@tensorflow/tfjs-backend-webgl';
import * as bodySegmentation from '@tensorflow-models/body-segmentation';
import { Upload, Video, Download, Loader2, Settings, Image as ImageIcon, Pipette } from 'lucide-react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { Muxer, ArrayBufferTarget } from 'webm-muxer';

function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

type BgMode = 'transparent' | 'color';
type RemovalMethod = 'ai' | 'color';

export default function App() {
  const [isLoaded, setIsLoaded] = useState(false);
  const [isLoading, setIsLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusText, setStatusText] = useState('');
  
  const [removalMethod, setRemovalMethod] = useState<RemovalMethod>('color');
  const [keyColor, setKeyColor] = useState('#00FF00');
  const [tolerance, setTolerance] = useState(0.2);
  
  const [bgMode, setBgMode] = useState<BgMode>('transparent');
  const [bgColor, setBgColor] = useState('#FF00FF');
  
  const segmenterRef = useRef<bodySegmentation.BodySegmenter | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    loadResources();
  }, []);

  const loadResources = async () => {
    try {
      setIsLoading(true);
      setStatusText('Loading AI Model...');
      
      await tf.setBackend('webgl');
      await tf.ready();
      
      const model = bodySegmentation.SupportedModels.MediaPipeSelfieSegmentation;
      const segmenterConfig: bodySegmentation.MediaPipeSelfieSegmentationTfjsModelConfig = {
        runtime: 'tfjs',
        modelType: 'general',
      };
      segmenterRef.current = await bodySegmentation.createSegmenter(model, segmenterConfig);
      
      setIsLoaded(true);
      setIsLoading(false);
      setStatusText('');
    } catch (err) {
      console.error('Error loading resources:', err);
      setLoadError(`Failed to load required resources: ${err instanceof Error ? err.message : String(err)}`);
      setIsLoading(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) {
      setFile(selected);
      const url = URL.createObjectURL(selected);
      setPreviewUrl(url);
      setResultUrl(null);
      setProgress(0);
    }
  };

  const hexToRgb = (hex: string) => {
    const cleanHex = hex.replace('#', '');
    return {
      r: parseInt(cleanHex.substring(0, 2), 16),
      g: parseInt(cleanHex.substring(2, 4), 16),
      b: parseInt(cleanHex.substring(4, 6), 16)
    };
  };

  const processVideo = async () => {
    if (!file || !previewUrl) return;
    if (removalMethod === 'ai' && !segmenterRef.current) return;
    
    try {
      setIsProcessing(true);
      setProgress(0);
      setResultUrl(null);
      setStatusText('Preparing video...');
      
      const segmenter = segmenterRef.current;
      
      const video = document.createElement('video');
      video.crossOrigin = 'anonymous';
      video.muted = true;
      video.playsInline = true;
      
      const loadedPromise = new Promise((resolve, reject) => {
        video.onloadedmetadata = resolve;
        video.onerror = reject;
      });
      
      video.src = previewUrl;
      
      if (video.readyState < 1) {
        await loadedPromise;
      }
      
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Could not get canvas context');
      
      const fps = 30;
      const duration = video.duration && video.duration !== Infinity ? video.duration : 10; // Fallback to 10s if duration is missing
      const totalFrames = Math.ceil(duration * fps);
      
      const isTransparent = bgMode === 'transparent';
      const encoderCodec = isTransparent ? 'vp8' : 'vp09.00.10.08';
      const muxerCodec = isTransparent ? 'V_VP8' : 'V_VP9';
      
      const encoderConfig: VideoEncoderConfig = {
        codec: encoderCodec,
        width: canvas.width,
        height: canvas.height,
        bitrate: 2_000_000,
        alpha: isTransparent ? 'keep' : 'discard',
        hardwareAcceleration: isTransparent ? 'prefer-software' : 'no-preference',
      };
      
      // Check if the configuration is supported
      const support = await VideoEncoder.isConfigSupported(encoderConfig);
      
      let useWebCodecs = true;
      if (!support.supported) {
        console.warn('VideoEncoder configuration not supported, falling back to MediaRecorder.', support);
        useWebCodecs = false;
      }
      
      let muxer: Muxer | null = null;
      let videoEncoder: VideoEncoder | null = null;
      let mediaRecorder: MediaRecorder | null = null;
      let recordingPromise: Promise<string> | null = null;
      
      if (useWebCodecs) {
        muxer = new Muxer({
          target: new ArrayBufferTarget(),
          video: {
            codec: muxerCodec,
            width: canvas.width,
            height: canvas.height,
            frameRate: fps,
            alpha: isTransparent,
          }
        });
        
        videoEncoder = new VideoEncoder({
          output: (chunk, meta) => muxer!.addVideoChunk(chunk, meta),
          error: e => {
            console.error('Encoder error:', e);
          }
        });
        
        videoEncoder.configure(encoderConfig);
      } else {
        // Fallback to MediaRecorder
        const stream = canvas.captureStream(fps);
        let mimeType = 'video/webm;codecs=vp8';
        if (!MediaRecorder.isTypeSupported(mimeType)) {
          mimeType = 'video/webm';
        }
        mediaRecorder = new MediaRecorder(stream, { mimeType });
        const chunks: BlobPart[] = [];
        
        mediaRecorder.ondataavailable = (e) => {
          if (e.data.size > 0) chunks.push(e.data);
        };
        
        recordingPromise = new Promise<string>((resolve, reject) => {
          mediaRecorder!.onstop = () => {
            const blob = new Blob(chunks, { type: mimeType });
            resolve(URL.createObjectURL(blob));
          };
          mediaRecorder!.onerror = reject;
        });
        
        mediaRecorder.start();
        video.play(); // Need to play in real-time for MediaRecorder
      }
      
      setStatusText('Processing frames...');
      
      const targetBg = hexToRgb(bgColor);
      const keyRgb = hexToRgb(keyColor);
      const tolSq = (tolerance * 255) * (tolerance * 255) * 3;
      
      let lastMaskData: ImageData | null = null;
      
      if (useWebCodecs) {
        // Offline frame-by-frame processing
        for (let frameIndex = 0; frameIndex < totalFrames; frameIndex++) {
          const currentTime = frameIndex / fps;
          
          if (Math.abs(video.currentTime - currentTime) > 0.01) {
            video.currentTime = currentTime;
            await new Promise<void>(resolve => {
              const handler = () => {
                video.removeEventListener('seeked', handler);
                resolve();
              };
              video.addEventListener('seeked', handler);
              setTimeout(() => {
                video.removeEventListener('seeked', handler);
                resolve();
              }, 500);
            });
          }
          
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          
          if (removalMethod === 'ai' && segmenter) {
            const segmentation = await segmenter.segmentPeople(canvas);
            let maskData = lastMaskData;
            
            if (segmentation && segmentation.length > 0) {
              const fg = {r: 255, g: 255, b: 255, a: 255};
              const bg = {r: 0, g: 0, b: 0, a: 255};
              maskData = await bodySegmentation.toBinaryMask(segmentation, fg, bg);
              lastMaskData = maskData;
            }
            
            if (maskData) {
              const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
              for (let j = 0; j < maskData.data.length; j += 4) {
                const isForeground = maskData.data[j] > 128;
                if (!isForeground) {
                  if (bgMode === 'transparent') {
                    imageData.data[j + 3] = 0;
                  } else {
                    imageData.data[j] = targetBg.r;
                    imageData.data[j + 1] = targetBg.g;
                    imageData.data[j + 2] = targetBg.b;
                    imageData.data[j + 3] = 255;
                  }
                }
              }
              ctx.putImageData(imageData, 0, 0);
            }
          } else if (removalMethod === 'color') {
            const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            const data = imageData.data;
            for (let i = 0; i < data.length; i += 4) {
              const r = data[i];
              const g = data[i+1];
              const b = data[i+2];
              const distSq = (r - keyRgb.r)**2 + (g - keyRgb.g)**2 + (b - keyRgb.b)**2;
              if (distSq <= tolSq) {
                if (bgMode === 'transparent') {
                  data[i+3] = 0;
                } else {
                  data[i] = targetBg.r;
                  data[i+1] = targetBg.g;
                  data[i+2] = targetBg.b;
                  data[i+3] = 255;
                }
              }
            }
            ctx.putImageData(imageData, 0, 0);
          }
          
          const timestampInMicroseconds = (frameIndex / fps) * 1_000_000;
          const frame = new VideoFrame(canvas, { timestamp: timestampInMicroseconds });
          
          if (videoEncoder!.state === 'closed') {
            frame.close();
            throw new Error('Video encoder closed unexpectedly.');
          }
          
          videoEncoder!.encode(frame, { keyFrame: frameIndex % 30 === 0 });
          frame.close();
          
          setProgress(Math.round((frameIndex / totalFrames) * 100));
        }
        
        setStatusText('Finalizing video...');
        await videoEncoder!.flush();
        muxer!.finalize();
        
        const buffer = muxer!.target.buffer;
        const blob = new Blob([buffer], { type: 'video/webm' });
        setResultUrl(URL.createObjectURL(blob));
        setProgress(100);
        
      } else {
        // Real-time processing fallback
        const processFrame = async () => {
          if (video.paused || video.ended) return;
          
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          
          if (removalMethod === 'ai' && segmenter) {
            try {
              const segmentation = await segmenter.segmentPeople(canvas);
              let maskData = lastMaskData;
              
              if (segmentation && segmentation.length > 0) {
                const fg = {r: 255, g: 255, b: 255, a: 255};
                const bg = {r: 0, g: 0, b: 0, a: 255};
                maskData = await bodySegmentation.toBinaryMask(segmentation, fg, bg);
                lastMaskData = maskData;
              }
              
              if (maskData) {
                const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
                for (let j = 0; j < maskData.data.length; j += 4) {
                  const isForeground = maskData.data[j] > 128;
                  if (!isForeground) {
                    if (bgMode === 'transparent') {
                      imageData.data[j + 3] = 0;
                    } else {
                      imageData.data[j] = targetBg.r;
                      imageData.data[j + 1] = targetBg.g;
                      imageData.data[j + 2] = targetBg.b;
                      imageData.data[j + 3] = 255;
                    }
                  }
                }
                ctx.putImageData(imageData, 0, 0);
              }
            } catch (e) {
              console.error('Frame processing error:', e);
            }
          } else if (removalMethod === 'color') {
            const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
            const data = imageData.data;
            for (let i = 0; i < data.length; i += 4) {
              const r = data[i];
              const g = data[i+1];
              const b = data[i+2];
              const distSq = (r - keyRgb.r)**2 + (g - keyRgb.g)**2 + (b - keyRgb.b)**2;
              if (distSq <= tolSq) {
                if (bgMode === 'transparent') {
                  data[i+3] = 0;
                } else {
                  data[i] = targetBg.r;
                  data[i+1] = targetBg.g;
                  data[i+2] = targetBg.b;
                  data[i+3] = 255;
                }
              }
            }
            ctx.putImageData(imageData, 0, 0);
          }
          
          if (video.duration) {
            setProgress(Math.min(100, Math.round((video.currentTime / video.duration) * 100)));
          }
          
          requestAnimationFrame(processFrame);
        };
        
        processFrame();
        
        await new Promise((resolve) => {
          video.onended = resolve;
        });
        
        setStatusText('Finalizing video...');
        mediaRecorder!.stop();
        
        const finalUrl = await recordingPromise!;
        setResultUrl(finalUrl);
        setProgress(100);
      }
      
    } catch (err) {
      console.error('Processing error:', err);
      alert(`An error occurred during processing: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsProcessing(false);
      setStatusText('');
    }
  };

  return (
    <div className="min-h-screen bg-[#050505] text-white font-sans selection:bg-[#F27D26] selection:text-white">
      <header className="border-b border-white/10 p-6">
        <div className="max-w-5xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 rounded-full bg-[#F27D26] flex items-center justify-center">
              <Video className="w-5 h-5 text-black" />
            </div>
            <h1 className="text-xl font-bold tracking-tight">Chroma<span className="text-[#F27D26]">Cut</span></h1>
          </div>
          <div className="text-xs font-mono text-white/50 uppercase tracking-widest">
            AI Background Removal
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto p-6 py-12">
        {loadError ? (
          <div className="bg-red-500/10 border border-red-500/20 rounded-2xl p-8 text-center">
            <p className="text-red-400">{loadError}</p>
          </div>
        ) : isLoading ? (
          <div className="flex flex-col items-center justify-center py-24 gap-4">
            <Loader2 className="w-8 h-8 text-[#F27D26] animate-spin" />
            <p className="text-white/60 font-mono text-sm uppercase tracking-wider">{statusText}</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
            
            <div className="lg:col-span-4 space-y-6">
              
              <div className="bg-[#111] border border-white/10 rounded-2xl p-6">
                <h2 className="text-sm font-semibold uppercase tracking-wider text-white/80 mb-4 flex items-center gap-2">
                  <Upload className="w-4 h-4" /> Input Media
                </h2>
                
                <label className="block w-full aspect-video border-2 border-dashed border-white/20 rounded-xl hover:border-[#F27D26]/50 hover:bg-[#F27D26]/5 transition-colors cursor-pointer flex flex-col items-center justify-center gap-3">
                  <input 
                    type="file" 
                    accept="video/*,image/gif" 
                    className="hidden" 
                    onChange={handleFileChange}
                    disabled={isProcessing}
                  />
                  <div className="w-12 h-12 rounded-full bg-white/5 flex items-center justify-center">
                    <Video className="w-6 h-6 text-white/60" />
                  </div>
                  <div className="text-center">
                    <p className="text-sm font-medium">Click to upload</p>
                    <p className="text-xs text-white/40 mt-1">MP4, WebM, or GIF</p>
                  </div>
                </label>
              </div>

              <div className={cn(
                "bg-[#111] border border-white/10 rounded-2xl p-6 transition-opacity space-y-6",
                !file && "opacity-50 pointer-events-none"
              )}>
                
                <div>
                  <h2 className="text-sm font-semibold uppercase tracking-wider text-white/80 mb-4 flex items-center gap-2">
                    <Pipette className="w-4 h-4" /> Removal Method
                  </h2>
                  <div className="grid grid-cols-2 gap-2 mb-4">
                    <button
                      onClick={() => setRemovalMethod('ai')}
                      className={cn(
                        "py-2 px-3 rounded-xl text-sm font-medium transition-colors border",
                        removalMethod === 'ai' 
                          ? "bg-white/10 border-white/20 text-white" 
                          : "bg-transparent border-transparent text-white/60 hover:bg-white/5"
                      )}
                    >
                      AI (Humans)
                    </button>
                    <button
                      onClick={() => setRemovalMethod('color')}
                      className={cn(
                        "py-2 px-3 rounded-xl text-sm font-medium transition-colors border",
                        removalMethod === 'color' 
                          ? "bg-white/10 border-white/20 text-white" 
                          : "bg-transparent border-transparent text-white/60 hover:bg-white/5"
                      )}
                    >
                      Color Key
                    </button>
                  </div>

                  {removalMethod === 'color' && (
                    <div className="space-y-4 p-4 bg-black/30 rounded-xl border border-white/5">
                      <div>
                        <label className="text-xs text-white/60 mb-2 block">Background Color to Remove</label>
                        <div className="flex items-center gap-3">
                          <input 
                            type="color" 
                            value={keyColor}
                            onChange={(e) => setKeyColor(e.target.value)}
                            className="w-8 h-8 rounded cursor-pointer bg-transparent border-0 p-0"
                          />
                          <span className="text-sm font-mono text-white/80 uppercase">{keyColor}</span>
                        </div>
                      </div>
                      <div>
                        <div className="flex justify-between text-xs text-white/60 mb-2">
                          <label>Tolerance</label>
                          <span>{Math.round(tolerance * 100)}%</span>
                        </div>
                        <input 
                          type="range" 
                          min="0" max="1" step="0.01"
                          value={tolerance}
                          onChange={(e) => setTolerance(parseFloat(e.target.value))}
                          className="w-full accent-[#F27D26]"
                        />
                      </div>
                    </div>
                  )}
                </div>

                <div>
                  <h2 className="text-sm font-semibold uppercase tracking-wider text-white/80 mb-4 flex items-center gap-2">
                    <Settings className="w-4 h-4" /> Output Background
                  </h2>
                  <div className="grid grid-cols-2 gap-2 mb-4">
                    <button
                      onClick={() => setBgMode('transparent')}
                      className={cn(
                        "py-2 px-3 rounded-xl text-sm font-medium transition-colors border",
                        bgMode === 'transparent' 
                          ? "bg-white/10 border-white/20 text-white" 
                          : "bg-transparent border-transparent text-white/60 hover:bg-white/5"
                      )}
                    >
                      Transparent
                    </button>
                    <button
                      onClick={() => setBgMode('color')}
                      className={cn(
                        "py-2 px-3 rounded-xl text-sm font-medium transition-colors border",
                        bgMode === 'color' 
                          ? "bg-white/10 border-white/20 text-white" 
                          : "bg-transparent border-transparent text-white/60 hover:bg-white/5"
                      )}
                    >
                      Solid Color
                    </button>
                  </div>

                  {bgMode === 'color' && (
                    <div className="flex items-center gap-3 p-3 bg-black/50 rounded-xl border border-white/5">
                      <input 
                        type="color" 
                        value={bgColor}
                        onChange={(e) => setBgColor(e.target.value)}
                        className="w-8 h-8 rounded cursor-pointer bg-transparent border-0 p-0"
                      />
                      <span className="text-sm font-mono text-white/80 uppercase">{bgColor}</span>
                    </div>
                  )}
                </div>
              </div>

              <button
                onClick={processVideo}
                disabled={!file || isProcessing}
                className={cn(
                  "w-full py-4 rounded-2xl font-bold text-lg transition-all flex items-center justify-center gap-2",
                  !file || isProcessing
                    ? "bg-white/5 text-white/30 cursor-not-allowed"
                    : "bg-[#F27D26] text-black hover:bg-[#ff8a33] hover:scale-[1.02] active:scale-[0.98]"
                )}
              >
                {isProcessing ? (
                  <>
                    <Loader2 className="w-5 h-5 animate-spin" />
                    Processing...
                  </>
                ) : (
                  <>Remove Background</>
                )}
              </button>
            </div>

            <div className="lg:col-span-8 space-y-6">
              
              {isProcessing && (
                <div className="bg-[#111] border border-white/10 rounded-2xl p-6">
                  <div className="flex justify-between text-sm mb-3">
                    <span className="text-white/60 font-mono uppercase tracking-wider">{statusText}</span>
                    <span className="font-mono text-[#F27D26]">{progress}%</span>
                  </div>
                  <div className="h-2 bg-black rounded-full overflow-hidden">
                    <div 
                      className="h-full bg-[#F27D26] transition-all duration-300 ease-out"
                      style={{ width: `${progress}%` }}
                    />
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div className="space-y-3">
                  <h3 className="text-xs font-mono text-white/50 uppercase tracking-widest">Original</h3>
                  <div className="aspect-[9/16] md:aspect-video bg-[#111] border border-white/10 rounded-2xl overflow-hidden relative flex items-center justify-center">
                    {previewUrl ? (
                      <video 
                        ref={videoRef}
                        src={previewUrl} 
                        className="w-full h-full object-contain"
                        controls
                        loop
                        muted
                        playsInline
                      />
                    ) : (
                      <div className="text-white/20 flex flex-col items-center gap-2">
                        <ImageIcon className="w-8 h-8" />
                        <span className="text-sm">No media selected</span>
                      </div>
                    )}
                  </div>
                </div>

                <div className="space-y-3">
                  <h3 className="text-xs font-mono text-white/50 uppercase tracking-widest">Result</h3>
                  <div className={cn(
                    "aspect-[9/16] md:aspect-video rounded-2xl overflow-hidden relative flex items-center justify-center border",
                    resultUrl ? "bg-black/50 border-white/20" : "bg-[#111] border-white/10"
                  )}>
                    {bgMode === 'transparent' && resultUrl && (
                      <div className="absolute inset-0 opacity-20" style={{
                        backgroundImage: 'linear-gradient(45deg, #808080 25%, transparent 25%), linear-gradient(-45deg, #808080 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #808080 75%), linear-gradient(-45deg, transparent 75%, #808080 75%)',
                        backgroundSize: '20px 20px',
                        backgroundPosition: '0 0, 0 10px, 10px -10px, -10px 0px'
                      }} />
                    )}
                    
                    {resultUrl ? (
                      <video 
                        src={resultUrl} 
                        className="w-full h-full object-contain relative z-10"
                        controls
                        loop
                        autoPlay
                        muted
                        playsInline
                      />
                    ) : (
                      <div className="text-white/20 flex flex-col items-center gap-2">
                        <Video className="w-8 h-8" />
                        <span className="text-sm">Processed result will appear here</span>
                      </div>
                    )}
                  </div>
                  
                  {resultUrl && (
                    <a 
                      href={resultUrl}
                      download="chromacut-result.webm"
                      className="w-full py-3 bg-white/10 hover:bg-white/20 border border-white/20 rounded-xl font-medium text-sm transition-colors flex items-center justify-center gap-2"
                    >
                      <Download className="w-4 h-4" />
                      Download WebM
                    </a>
                  )}
                </div>
              </div>
            </div>
            
          </div>
        )}
      </main>
    </div>
  );
}
