#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// One context per renderer process. Python owns the bounded texture cache.
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
enum Pass { Beauty, Shadow, Height, Labels };
enum { Samples = 4 };
static id<MTLRenderPipelineState> pipelines[4];
static id<MTLComputePipelineState> sensor, lens;
static id<MTLTexture> noisy, blurred;
static id<MTLDepthStencilState> depthTest;
static id<MTLTexture> color, msColor, msDepth, info, depth, shadowMap, heightMap;

static id<MTLTexture> target(int w, int h, MTLPixelFormat format, BOOL readable) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    t.storageMode = readable ? MTLStorageModeShared : MTLStorageModePrivate;
    return [gpu newTextureWithDescriptor:t];
}

// Only the resolved image leaves tile memory on Apple GPUs.
static id<MTLTexture> multisample(int w, int h, MTLPixelFormat format) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    t.textureType = MTLTextureType2DMultisample;
    t.sampleCount = Samples;
    t.storageMode =
        [gpu supportsFamily:MTLGPUFamilyApple1] ? MTLStorageModeMemoryless : MTLStorageModePrivate;
    t.usage = MTLTextureUsageRenderTarget;
    return [gpu newTextureWithDescriptor:t];
}

int initialize(const char *source) {
    @autoreleasepool {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu)
            return 1;
        queue = [gpu newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                               options:nil
                                                 error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 2;
        }
        for (int s = Beauty; s <= Labels; s++) {
            if (s == Height) {
                pipelines[s] = pipelines[Shadow];
                continue;
            }
            MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
            p.vertexFunction = [lib newFunctionWithName:@"project"];
            p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (s == Beauty) {
                p.rasterSampleCount = Samples;
                p.fragmentFunction = [lib newFunctionWithName:@"shade"];
                p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            } else if (s == Labels) {
                p.fragmentFunction = [lib newFunctionWithName:@"labels"];
                p.colorAttachments[0].pixelFormat = MTLPixelFormatRG32Float;
            }
            pipelines[s] = [gpu newRenderPipelineStateWithDescriptor:p error:&err];
            if (!pipelines[s]) {
                NSLog(@"%@", err);
                return 3;
            }
        }
        sensor = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sensorNoise"]
                                                    error:&err];
        lens = [gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"defocus"]
                                                  error:&err];
        if (!sensor || !lens) {
            NSLog(@"%@", err);
            return 4;
        }
        MTLDepthStencilDescriptor *z = [MTLDepthStencilDescriptor new];
        z.depthWriteEnabled = YES;
        z.depthCompareFunction = MTLCompareFunctionLess;
        depthTest = [gpu newDepthStencilStateWithDescriptor:z];
        shadowMap = target(2048, 2048, MTLPixelFormatDepth32Float, NO);
        heightMap = target(1024, 1024, MTLPixelFormatDepth32Float, NO);
        return !(heightMap && shadowMap && queue && depthTest);
    }
}

int deviceInfo(char *name_buf, int buf_len, uint64_t *max_working_set) {
    @autoreleasepool {
        if (!gpu)
            return 1;
        if (buf_len > 0)
            snprintf(name_buf, buf_len, "%s", gpu.name.UTF8String);
        *max_working_set = (uint64_t)gpu.recommendedMaxWorkingSetSize;
        return 0;
    }
}

void *upload(int w, int h, const void *rgba) {
    @autoreleasepool {
        MTLTextureDescriptor *t =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:w
                                                              height:h
                                                           mipmapped:YES];
        t.storageMode = MTLStorageModeShared;
        t.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [gpu newTextureWithDescriptor:t];
        if (!tex)
            return NULL;
        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
               mipmapLevel:0
                 withBytes:rgba
               bytesPerRow:w * 4];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit generateMipmapsForTexture:tex];
        [blit endEncoding];
        [cmd commit];
        return (__bridge_retained void *)tex;
    }
}

void *uploadVertices(const void *vertices, size_t length) {
    @autoreleasepool {
        id<MTLBuffer> buffer = [gpu newBufferWithBytes:vertices
                                                length:length
                                               options:MTLResourceStorageModeShared];
        return (__bridge_retained void *)buffer;
    }
}

void dropResource(void *ptr) { CFRelease(ptr); }

int draw(int w, int h, int count, const float *camera, const float *objects, void **images,
         void **buffers, const float *sheet, size_t sheetBytes, void *rgba, void *aux, float reflection, float noise,
         uint32_t seed, float focus, float scale) {
    @autoreleasepool {
        if (!msColor || !msDepth || w != color.width || h != color.height) {
            color = target(w, h, MTLPixelFormatRGBA8Unorm, YES);
            msColor = multisample(w, h, MTLPixelFormatRGBA8Unorm);
            msDepth = multisample(w, h, MTLPixelFormatDepth32Float);
        }
        if (!color || !msColor || !msDepth)
            return 1;
        // ID and depth must describe one physical surface at the pixel centre.
        // Averaging across an edge would generate spurious labels.
        if ((aux || scale > 0) && (!depth || w != info.width || h != info.height)) {
            info = target(w, h, MTLPixelFormatRG32Float, YES);
            depth = target(w, h, MTLPixelFormatDepth32Float, NO);
        }
        if ((aux || scale > 0) && (!info || !depth))
            return 1;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        // Same sampled height field in every pass. Each point holds XYZ and -dz/dXY.
        id<MTLBuffer> surface = nil;
        if (sheet) {
            surface = [gpu newBufferWithBytes:sheet
                                       length:sheetBytes
                                      options:MTLResourceStorageModeShared];
            if (!surface)
                return 1;
        }
        id<MTLTexture> depths[] = {msDepth, shadowMap, heightMap, depth};
        for (int s = (aux || scale > 0) ? Labels : Height; s >= Beauty; --s) {
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.depthAttachment.texture = depths[s];
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = 1;
            pass.depthAttachment.storeAction =
                (s == Shadow || s == Height) ? MTLStoreActionStore : MTLStoreActionDontCare;
            MTLRenderPassColorAttachmentDescriptor *output = pass.colorAttachments[0];
            if (s == Beauty) {
                output.texture = msColor;
                output.resolveTexture = color;
                output.loadAction = MTLLoadActionClear;
                output.clearColor = MTLClearColorMake(.68, .68, .68, 1);
                output.storeAction = MTLStoreActionMultisampleResolve;
            } else if (s == Labels) {
                output.texture = info;
                output.loadAction = MTLLoadActionClear;
                output.clearColor = MTLClearColorMake(0, 0, 0, 0);
                output.storeAction = MTLStoreActionStore;
            }
            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:pipelines[s]];
            [enc setDepthStencilState:depthTest];
            [enc setVertexBytes:camera length:64 atIndex:0];
            [enc setVertexBytes:camera length:32 atIndex:3];
            int projection = s == Labels ? Beauty : s;
            [enc setVertexBytes:&projection length:4 atIndex:2];
            if (s == Beauty || s == Labels)
                [enc setFragmentBytes:camera length:64 atIndex:0];
            if (s == Beauty) {
                [enc setFragmentBytes:&reflection length:sizeof(reflection) atIndex:1];
                [enc setFragmentTexture:shadowMap atIndex:1];
                [enc setFragmentTexture:heightMap atIndex:2];
            }
            for (int i = 0; i < count; ++i) {
                const float *p = objects + 16 * i;
                [enc setVertexBytes:p length:64 atIndex:1];
                if (s == Beauty)
                    [enc setFragmentTexture:(__bridge id<MTLTexture>)images[i] atIndex:0];
                NSUInteger vertices;
                if (buffers[i]) {
                    id<MTLBuffer> mesh = (__bridge id<MTLBuffer>)buffers[i];
                    [enc setVertexBuffer:mesh offset:0 atIndex:3];
                    vertices = mesh.length / (8 * sizeof(float));
                } else if (p[15] > 0) {
                    [enc setVertexBuffer:surface offset:0 atIndex:3];
                    int n = (int)p[15] - 1;
                    vertices = 6 * (2 * n * n + 4 * n);
                } else {
                    vertices = 12 * ((int)p[8] - 1);
                }
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:vertices];
            }
            [enc endEncoding];
        }
        // Resolve coverage, then lens blur, then sensor noise. Never filter labels.
        id<MTLTexture> result = color;
        for (int stage = 0; stage < 2; stage++) {
            if (stage == 0 && scale <= 0)
                continue;
            if (stage == 1 && noise <= 0)
                continue;
            id<MTLTexture> output = stage == 0 ? blurred : noisy;
            if (output.width != w || output.height != h) {
                MTLTextureDescriptor *t = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                 width:w
                                                height:h
                                             mipmapped:NO];
                t.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
                t.storageMode = MTLStorageModeShared;
                output = [gpu newTextureWithDescriptor:t];
                if (!output)
                    return 1;
                if (stage == 0)
                    blurred = output;
                else
                    noisy = output;
            }
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setTexture:result atIndex:0];
            [enc setTexture:output atIndex:1];
            if (stage == 0) {
                [enc setComputePipelineState:lens];
                [enc setTexture:info atIndex:2];
                [enc setBytes:&focus length:sizeof(focus) atIndex:0];
                [enc setBytes:&scale length:sizeof(scale) atIndex:1];
            } else {
                [enc setComputePipelineState:sensor];
                [enc setBytes:&noise length:sizeof(noise) atIndex:0];
                [enc setBytes:&seed length:sizeof(seed) atIndex:1];
            }
            [enc dispatchThreadgroups:MTLSizeMake((w + 15) / 16, (h + 15) / 16, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
            result = output;
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@", cmd.error);
            return 2;
        }
        [result getBytes:rgba
             bytesPerRow:w * 4
              fromRegion:MTLRegionMake2D(0, 0, w, h)
             mipmapLevel:0];
        if (aux)
            [info getBytes:aux
                bytesPerRow:w * 8
                 fromRegion:MTLRegionMake2D(0, 0, w, h)
                mipmapLevel:0];
        return 0;
    }
}
