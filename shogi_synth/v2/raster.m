#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// One context per renderer process. Python owns the bounded texture cache.
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLRenderPipelineState> pipelines[2];
static id<MTLDepthStencilState> depthTest;
static id<MTLTexture> color, info, depth, shadowMap, heightMap;

static id<MTLTexture> target(int w, int h, MTLPixelFormat format, BOOL readable) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    t.storageMode = readable ? MTLStorageModeShared : MTLStorageModePrivate;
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
        for (int s = 0; s < 2; s++) {
            MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
            p.vertexFunction = [lib newFunctionWithName:@"project"];
            p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            if (!s) {
                p.fragmentFunction = [lib newFunctionWithName:@"shade"];
                p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
                p.colorAttachments[1].pixelFormat = MTLPixelFormatRG32Float;
            }
            pipelines[s] = [gpu newRenderPipelineStateWithDescriptor:p error:&err];
            if (!pipelines[s]) {
                NSLog(@"%@", err);
                return 3;
            }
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

void dropTexture(void *ptr) { CFRelease(ptr); }

int draw(int w, int h, int count, const float *camera, const float *objects, void **images,
         void *rgba, void *aux) {
    @autoreleasepool {
        if (!info || !depth || w != color.width || h != color.height) {
            color = target(w, h, MTLPixelFormatRGBA8Unorm, YES);
            info = target(w, h, MTLPixelFormatRG32Float, YES);
            depth = target(w, h, MTLPixelFormatDepth32Float, NO);
        }
        if (!color || !info || !depth)
            return 1;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        for (int s = 2; s >= 0; --s) {
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.depthAttachment.texture = s == 2 ? heightMap : (s ? shadowMap : depth);
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.clearDepth = 1;
            pass.depthAttachment.storeAction = s ? MTLStoreActionStore : MTLStoreActionDontCare;
            if (!s) {
                for (int i = 0; i < 2; ++i) {
                    pass.colorAttachments[i].texture = i ? info : color;
                    pass.colorAttachments[i].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[i].clearColor =
                        i ? MTLClearColorMake(0, 0, 0, 0) : MTLClearColorMake(.68, .68, .68, 1);
                    pass.colorAttachments[i].storeAction =
                        (i && !aux) ? MTLStoreActionDontCare : MTLStoreActionStore;
                }
            }
            id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:pipelines[s != 0]];
            [enc setDepthStencilState:depthTest];
            [enc setVertexBytes:camera length:64 atIndex:0];
            [enc setVertexBytes:&s length:4 atIndex:2];
            if (!s) {
                [enc setFragmentTexture:shadowMap atIndex:1];
                [enc setFragmentTexture:heightMap atIndex:2];
                [enc setFragmentBytes:camera length:64 atIndex:0];
            }
            for (int i = 0; i < count; ++i) {
                const float *p = objects + 12 * i;
                [enc setVertexBytes:p length:48 atIndex:1];
                if (!s)
                    [enc setFragmentTexture:(__bridge id<MTLTexture>)images[i] atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:12 * ((int)p[8] - 1)];
            }
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"%@", cmd.error);
            return 2;
        }
        [color getBytes:rgba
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
