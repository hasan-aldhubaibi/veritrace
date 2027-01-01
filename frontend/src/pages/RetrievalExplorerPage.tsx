import React from 'react';
import { ChunkViewer } from '../components/explorer/ChunkViewer';
import { RetrieverComparisonLab } from '../components/explorer/RetrieverComparisonLab';
import type { DocumentMetadata } from '../types/api';

interface RetrievalExplorerPageProps {
  documents: DocumentMetadata[];
}

export const RetrievalExplorerPage: React.FC<RetrievalExplorerPageProps> = ({ documents }) => (
  <div className="max-w-[1680px] mx-auto px-4 sm:px-6 py-5 space-y-6">
    <RetrieverComparisonLab />
    <ChunkViewer documents={documents} />
  </div>
);
